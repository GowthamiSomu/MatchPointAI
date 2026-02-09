"""
LoRA/QLoRA Fine-Tuning Demonstration

WHAT: Demonstrates LoRA fine-tuning setup for tennis domain
WHY: 
  - Generic LLMs lack tennis-specific knowledge
  - Fine-tuning improves tactical analysis accuracy
  - LoRA is parameter-efficient (only updates <1% of parameters)
  
HOW:
  - Uses HuggingFace PEFT (Parameter-Efficient Fine-Tuning)
  - LoRA: Low-Rank Adaptation - adds trainable rank decomposition matrices
  - QLoRA: Quantized LoRA - uses 4-bit quantization for memory efficiency
  
WHAT IS LORA?
  Traditional fine-tuning updates all model parameters (billions).
  LoRA freezes base model and adds small "adapter" layers.
  
  Example:
    Base model: 7B parameters (frozen)
    LoRA adapters: 4M parameters (trainable)
    Memory: 1/100th of full fine-tuning
    
  Math:
    W = W₀ + ΔW
    ΔW = BA  (B is m×r, A is r×n, where r << min(m,n))
    
  Only B and A are trained, W₀ stays frozen.

USAGE:
    python scripts/finetune_demo.py \\
        --model_name mistralai/Mistral-7B-v0.1 \\
        --dataset_path data/tennis_qa.jsonl \\
        --output_dir models/mistral-tennis-lora \\
        --use_qlora
    
DEBUGGING:
    - Check GPU memory usage (should be ~16GB for 7B model with QLoRA)
    - Monitor loss curves (should decrease steadily)
    - Validate on held-out test set
"""

import argparse
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import structlog
import torch
from datasets import Dataset, load_dataset
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

logger = structlog.get_logger()


@dataclass
class FinetuneConfig:
    """Configuration for LoRA fine-tuning"""
    
    # Model settings
    model_name: str = "mistralai/Mistral-7B-v0.1"
    use_qlora: bool = True  # Use 4-bit quantization
    
    # LoRA settings
    lora_r: int = 16  # Rank of update matrices
    lora_alpha: int = 32  # Scaling factor (alpha/r determines strength)
    lora_dropout: float = 0.05
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    # Training settings
    output_dir: str = "./models/mistral-tennis-lora"
    dataset_path: str = "./data/tennis_qa.jsonl"
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4  # Effective batch size = 16
    learning_rate: float = 2e-4
    max_length: int = 512
    
    # Optimization
    fp16: bool = True
    gradient_checkpointing: bool = True
    
    # Logging
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100


class TennisFinetuner:
    """
    Fine-tune LLM for tennis domain using LoRA/QLoRA
    
    INTEGRATION:
        After fine-tuning, load adapter in agents:
        
        from peft import PeftModel
        
        base_model = AutoModelForCausalLM.from_pretrained("mistralai/Mistral-7B-v0.1")
        model = PeftModel.from_pretrained(base_model, "models/mistral-tennis-lora")
    """
    
    def __init__(self, config: FinetuneConfig):
        """
        Args:
            config: Fine-tuning configuration
        """
        self.config = config
        
        logger.info(
            "TennisFinetuner initialized",
            model=config.model_name,
            use_qlora=config.use_qlora,
            lora_r=config.lora_r
        )
    
    def prepare_dataset(self) -> Dataset:
        """
        Prepare training dataset from tennis Q&A data
        
        Expected format (JSONL):
        {
            "query": "What is Djokovic's serve pattern?",
            "context": "Djokovic targets the backhand...",
            "response": "Djokovic primarily serves to the backhand side..."
        }
        
        Returns:
            HuggingFace Dataset
        """
        logger.info("Loading dataset", path=self.config.dataset_path)
        
        # Load JSONL file
        examples = []
        with open(self.config.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                examples.append(json.loads(line))
        
        # Convert to HuggingFace Dataset
        dataset = Dataset.from_list(examples)
        
        # Split train/eval (90/10)
        dataset = dataset.train_test_split(test_size=0.1, seed=42)
        
        logger.info(
            "Dataset loaded",
            train_size=len(dataset["train"]),
            eval_size=len(dataset["test"])
        )
        
        return dataset
    
    def format_prompt(self, example: Dict) -> str:
        """
        Format example as prompt for instruction tuning
        
        Uses Alpaca-style format:
        ### Instruction:
        {query}
        
        ### Context:
        {context}
        
        ### Response:
        {response}
        """
        prompt = f"""### Instruction:
{example['query']}

### Context:
{example['context']}

### Response:
{example['response']}"""
        
        return prompt
    
    def load_model_and_tokenizer(self):
        """
        Load base model and tokenizer with optional quantization
        
        Returns:
            (model, tokenizer)
        """
        logger.info("Loading model", model_name=self.config.model_name)
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        
        # Quantization config for QLoRA
        if self.config.use_qlora:
            logger.info("Using 4-bit quantization (QLoRA)")
            
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",  # Normal Float 4
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True  # Nested quantization
            )
            
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                trust_remote_code=True
            )
            
            # Prepare for k-bit training
            model = prepare_model_for_kbit_training(model)
            
        else:
            logger.info("Loading model in full precision")
            
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.config.fp16 else torch.float32
            )
        
        # Enable gradient checkpointing
        if self.config.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        
        logger.info(
            "Model loaded",
            parameters=sum(p.numel() for p in model.parameters()),
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
        )
        
        return model, tokenizer
    
    def setup_lora(self, model):
        """
        Configure and apply LoRA to model
        
        Args:
            model: Base model
            
        Returns:
            PEFT model with LoRA adapters
        """
        logger.info("Setting up LoRA", r=self.config.lora_r)
        
        # LoRA configuration
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=self.config.target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        # Apply LoRA
        model = get_peft_model(model, lora_config)
        
        # Print trainable parameters
        trainable_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in model.parameters())
        
        logger.info(
            "LoRA applied",
            trainable_params=trainable_params,
            total_params=total_params,
            trainable_pct=100 * trainable_params / total_params
        )
        
        model.print_trainable_parameters()
        
        return model
    
    def preprocess_function(self, examples, tokenizer):
        """
        Tokenize examples for training
        
        Args:
            examples: Batch of examples
            tokenizer: Tokenizer
            
        Returns:
            Tokenized inputs
        """
        # Format prompts
        prompts = [
            self.format_prompt(ex)
            for ex in examples
        ]
        
        # Tokenize
        tokenized = tokenizer(
            prompts,
            truncation=True,
            max_length=self.config.max_length,
            padding="max_length"
        )
        
        # Labels = inputs (causal LM objective)
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    def train(self):
        """
        Execute LoRA fine-tuning
        
        Steps:
        1. Load dataset
        2. Load model with optional quantization
        3. Apply LoRA
        4. Train with HuggingFace Trainer
        5. Save adapter weights
        """
        logger.info("Starting fine-tuning")
        
        # 1. Load dataset
        dataset = self.prepare_dataset()
        
        # 2. Load model and tokenizer
        model, tokenizer = self.load_model_and_tokenizer()
        
        # 3. Apply LoRA
        model = self.setup_lora(model)
        
        # 4. Preprocess dataset
        logger.info("Preprocessing dataset")
        
        def preprocess(examples):
            return self.preprocess_function(examples, tokenizer)
        
        tokenized_dataset = dataset.map(
            preprocess,
            batched=True,
            remove_columns=dataset["train"].column_names
        )
        
        # 5. Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            fp16=self.config.fp16,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            push_to_hub=False,
            report_to=["tensorboard"]
        )
        
        # 6. Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False  # Causal LM, not masked LM
        )
        
        # 7. Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["test"],
            data_collator=data_collator
        )
        
        # 8. Train
        logger.info("Training started")
        trainer.train()
        
        # 9. Save adapter
        logger.info("Saving model", output_dir=self.config.output_dir)
        trainer.save_model()
        tokenizer.save_pretrained(self.config.output_dir)
        
        logger.info("Training complete!")
        
        return trainer


def create_sample_dataset(output_path: str = "./data/tennis_qa.jsonl"):
    """
    Create sample tennis Q&A dataset for demonstration
    
    In production, this would be extracted from:
    - Match commentary
    - Player interviews
    - Tactical analysis articles
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    examples = [
        {
            "query": "What is Djokovic's serve pattern on break points?",
            "context": "Djokovic's serve strategy focuses on the backhand side, especially in pressure situations. His first serve percentage on break points is 65%.",
            "response": "Djokovic primarily targets the opponent's backhand on break points, maintaining a 65% first serve percentage. He uses variation between slice and topspin serves to keep opponents guessing."
        },
        {
            "query": "How does Nadal approach baseline rallies on clay?",
            "context": "Nadal's clay court strategy revolves around heavy topspin forehands to the opponent's backhand, gradually moving them off the court.",
            "response": "On clay, Nadal employs heavy topspin forehands to the backhand side, using the high bounce to dictate rallies. He gradually constructs points by moving opponents wide before finishing with inside-out forehands."
        },
        {
            "query": "What is Federer's approach shot technique?",
            "context": "Federer's approach shots typically use backhand slice down the line, followed by closing at net for volleys.",
            "response": "Federer favors a backhand slice approach down the line, using the low bounce to limit passing shot angles. He then closes quickly to the net for volleys, targeting open court."
        },
        # Add more examples...
    ]
    
    with open(output_path, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example) + "\n")
    
    print(f"✓ Created sample dataset: {output_path}")
    print(f"  Examples: {len(examples)}")


def main():
    """Demo entry point"""
    
    # Configure logging
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer()
        ]
    )
    
    parser = argparse.ArgumentParser(
        description="LoRA/QLoRA Fine-tuning Demo for Tennis Domain"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="mistralai/Mistral-7B-v0.1",
        help="Base model to fine-tune"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="./data/tennis_qa.jsonl",
        help="Path to training dataset (JSONL)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./models/mistral-tennis-lora",
        help="Output directory for adapter weights"
    )
    parser.add_argument(
        "--use_qlora",
        action="store_true",
        default=True,
        help="Use 4-bit quantization (QLoRA)"
    )
    parser.add_argument(
        "--create_sample_data",
        action="store_true",
        help="Create sample dataset and exit"
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=16,
        help="LoRA rank"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    
    args = parser.parse_args()
    
    # Create sample dataset if requested
    if args.create_sample_data:
        create_sample_dataset(args.dataset_path)
        return
    
    print("=" * 70)
    print("LoRA Fine-Tuning Demo - Tennis Domain")
    print("=" * 70)
    print()
    print("WHAT THIS DOES:")
    print("  - Loads base LLM (e.g., Mistral-7B)")
    print("  - Applies LoRA adapters (trainable: <1% of parameters)")
    print("  - Fine-tunes on tennis Q&A data")
    print("  - Saves adapter weights for inference")
    print()
    print("REQUIREMENTS:")
    print("  - GPU with 16GB+ VRAM (for QLoRA)")
    print("  - Python packages: transformers, peft, bitsandbytes")
    print()
    print("=" * 70)
    print()
    
    # Check if dataset exists
    if not os.path.exists(args.dataset_path):
        print(f"❌ Dataset not found: {args.dataset_path}")
        print(f"   Create sample data with:")
        print(f"   python {__file__} --create_sample_data")
        return
    
    # Create config
    config = FinetuneConfig(
        model_name=args.model_name,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        use_qlora=args.use_qlora,
        lora_r=args.lora_r,
        num_epochs=args.num_epochs
    )
    
    # Initialize finetuner
    finetuner = TennisFinetuner(config)
    
    # Train
    try:
        trainer = finetuner.train()
        
        print()
        print("=" * 70)
        print("✓ Fine-tuning complete!")
        print(f"  Adapter saved to: {config.output_dir}")
        print()
        print("USAGE:")
        print("  from peft import PeftModel")
        print(f"  model = PeftModel.from_pretrained(base_model, '{config.output_dir}')")
        print("=" * 70)
        
    except Exception as e:
        logger.error("Fine-tuning failed", error=str(e))
        raise


if __name__ == "__main__":
    main()
