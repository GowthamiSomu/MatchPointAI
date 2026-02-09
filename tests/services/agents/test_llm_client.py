"""
Unit tests for LLM Client

Tests Google Gemini and Ollama integration.
Validates initialization, inference, retries, and error handling.

Run:
    pytest tests/services/agents/test_llm_client.py -v
    pytest tests/services/agents/test_llm_client.py::TestLLMClientGemini -v
"""

import pytest
import os
from unittest.mock import Mock, patch, MagicMock
from services.agents.llm_client import LLMClient, LLMResponse


class TestLLMResponse:
    """Tests for LLMResponse dataclass"""
    
    def test_llm_response_creation(self):
        """Test LLMResponse can be created with valid fields"""
        response = LLMResponse(
            content="Test content",
            model="gemini-2.5-flash",
            tokens_used=100,
            latency_ms=250.5
        )
        
        assert response.content == "Test content"
        assert response.model == "gemini-2.5-flash"
        assert response.tokens_used == 100
        assert response.latency_ms == 250.5
        assert response.finish_reason == "stop"
    
    def test_llm_response_string_representation(self):
        """Test __str__ method returns expected format"""
        response = LLMResponse(
            content="Test",
            model="gemini-2.5-flash",
            tokens_used=50,
            latency_ms=123.456
        )
        
        str_repr = str(response)
        assert "gemini-2.5-flash" in str_repr
        assert "tokens=50" in str_repr
        assert "123ms" in str_repr


class TestLLMClientInitialization:
    """Tests for LLM client initialization"""
    
    @patch.dict(os.environ, {"GOOGLE_API_KEY": "test-api-key"})
    @patch('services.agents.llm_client.genai')
    def test_gemini_initialization_success(self, mock_genai):
        """Test successful Gemini initialization"""
        mock_model = Mock()
        mock_genai.GenerativeModel.return_value = mock_model
        
        client = LLMClient(provider="gemini")
        
        assert client.provider == "gemini"
        assert client.model == "gemini-2.5-flash"
        mock_genai.configure.assert_called_once_with(api_key="test-api-key")
    
    @patch.dict(os.environ, {}, clear=True)
    def test_gemini_missing_api_key(self):
        """Test Gemini initialization fails without API key"""
        with pytest.raises(ValueError, match="GOOGLE_API_KEY not set"):
            LLMClient(provider="gemini")
    
    @patch('services.agents.llm_client.ollama')
    def test_ollama_initialization_success(self, mock_ollama):
        """Test successful Ollama initialization"""
        mock_ollama.list.return_value = []
        
        client = LLMClient(provider="ollama", model="llama2")
        
        assert client.provider == "ollama"
        assert client.model == "llama2"
        mock_ollama.list.assert_called_once()
    
    @patch('services.agents.llm_client.ollama')
    def test_ollama_not_running(self, mock_ollama):
        """Test Ollama initialization fails if not running"""
        mock_ollama.list.side_effect = ConnectionError("Connection refused")
        
        with pytest.raises(ConnectionError, match="Ollama not running"):
            LLMClient(provider="ollama")
    
    def test_unsupported_provider(self):
        """Test initialization fails with unsupported provider"""
        with pytest.raises(ValueError, match="Unsupported provider"):
            LLMClient(provider="invalid_provider")
    
    @patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"})
    @patch('services.agents.llm_client.genai')
    def test_custom_model_and_temperature(self, mock_genai):
        """Test initialization with custom model and temperature"""
        mock_genai.GenerativeModel.return_value = Mock()
        
        client = LLMClient(
            provider="gemini",
            model="gemini-1.5-pro",
            temperature=0.2
        )
        
        assert client.model == "gemini-1.5-pro"
        assert client.temperature == 0.2


class TestLLMClientGemini:
    """Tests for Gemini inference"""
    
    @patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"})
    @patch('services.agents.llm_client.genai')
    def test_gemini_generate_success(self, mock_genai):
        """Test successful Gemini text generation"""
        # Setup mock
        mock_response = Mock()
        mock_response.text = "This is a tennis match analysis."
        
        mock_model = Mock()
        mock_model.generate_content.return_value = mock_response
        mock_genai.GenerativeModel.return_value = mock_model
        
        # Create client and generate
        client = LLMClient(provider="gemini")
        response = client.generate(
            system="You are a tennis analyst",
            user="Analyze this match",
            temperature=0.7
        )
        
        # Assertions
        assert isinstance(response, LLMResponse)
        assert response.content == "This is a tennis match analysis."
        # Token count is estimated: (prompt + response) // 4
        assert response.tokens_used > 0
        assert response.model == "gemini-2.5-flash"
        assert response.latency_ms >= 0
    
    @patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"})
    @patch('services.agents.llm_client.genai')
    def test_gemini_retry_on_failure(self, mock_genai):
        """Test retry logic on API failure"""
        mock_model = Mock()
        
        # Fail twice, then succeed
        mock_model.generate_content.side_effect = [
            Exception("Rate limit"),
            Exception("Temporary error"),
            Mock(text="Success")
        ]
        
        mock_genai.GenerativeModel.return_value = mock_model
        
        client = LLMClient(provider="gemini", max_retries=3)
        response = client.generate(
            system="System prompt",
            user="User prompt"
        )
        
        assert response.content == "Success"
        assert mock_model.generate_content.call_count == 3
    
    @patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"})
    @patch('services.agents.llm_client.genai')
    def test_gemini_max_retries_exceeded(self, mock_genai):
        """Test failure after max retries"""
        mock_model = Mock()
        mock_model.generate_content.side_effect = Exception("Persistent error")
        mock_genai.GenerativeModel.return_value = mock_model
        
        client = LLMClient(provider="gemini", max_retries=2)
        
        with pytest.raises(Exception, match="Persistent error"):
            client.generate(system="Test", user="Test")


class TestLLMClientOllama:
    """Tests for Ollama inference"""
    
    @patch('services.agents.llm_client.ollama')
    def test_ollama_generate_success(self, mock_ollama):
        """Test successful Ollama text generation"""
        # Setup mock
        mock_ollama.list.return_value = []
        mock_ollama.chat.return_value = {
            'message': {'content': 'Ollama response'},
            'eval_count': 200
        }
        
        # Create client and generate
        client = LLMClient(provider="ollama", model="llama2")
        response = client.generate(
            system="You are helpful",
            user="Hello"
        )
        
        # Assertions
        assert isinstance(response, LLMResponse)
        assert response.content == "Ollama response"
        assert response.tokens_used == 200
        assert response.model == "llama2"
    
    @patch('services.agents.llm_client.ollama')
    def test_ollama_with_temperature(self, mock_ollama):
        """Test Ollama with custom temperature"""
        mock_ollama.list.return_value = []
        mock_ollama.chat.return_value = {
            'message': {'content': 'Response'},
            'eval_count': 50
        }
        
        client = LLMClient(provider="ollama", temperature=0.9)
        client.generate(system="Test", user="Test")
        
        # Verify temperature was passed
        call_args = mock_ollama.chat.call_args
        assert call_args[1]['options']['temperature'] == 0.9


class TestLLMClientHelpers:
    """Tests for helper functions"""
    
    @patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"})
    @patch('services.agents.llm_client.genai')
    def test_get_llm_client_default(self, mock_genai):
        """Test get_llm_client helper with defaults"""
        from services.agents.llm_client import get_llm_client
        
        mock_genai.GenerativeModel.return_value = Mock()
        
        # Should use defaults from config (gemini provider)
        client = get_llm_client()
        assert client.provider in ["gemini", "ollama"]  # Depends on config
        assert isinstance(client.model, str)
    
    @patch('services.agents.llm_client.ollama')
    def test_get_llm_client_from_env(self, mock_ollama):
        """Test get_llm_client with custom provider parameter"""
        from services.agents.llm_client import LLMClient
        
        mock_ollama.list.return_value = []
        
        # Direct instantiation with provider parameter
        client = LLMClient(provider="ollama", model="mistral")
        assert client.provider == "ollama"
        assert client.model == "mistral"


class TestLLMClientIntegration:
    """Integration tests requiring actual API keys (skip in CI)"""
    
    @pytest.mark.integration
    @pytest.mark.skipif(
        not os.getenv("GOOGLE_API_KEY"),
        reason="GOOGLE_API_KEY not set"
    )
    def test_real_gemini_inference(self):
        """Test actual Gemini API call (requires API key)
        
        Note: This test may fail with 429 errors on free tier due to rate limits.
        This is expected behavior and does not indicate a code issue.
        """
        import google.api_core.exceptions
        
        try:
            client = LLMClient(provider="gemini")
            response = client.generate(
                system="You are a brief assistant",
                user="Say 'test passed' in 2 words"
            )
            
            assert isinstance(response, LLMResponse)
            assert len(response.content) > 0
            assert response.tokens_used > 0
            assert response.latency_ms > 0
        except google.api_core.exceptions.ResourceExhausted:
            pytest.skip("Rate limit exceeded (429) - expected on free tier")
    
    @pytest.mark.skipif(
        not os.getenv("OLLAMA_AVAILABLE"),
        reason="Ollama not running"
    )
    def test_real_ollama_inference(self):
        """Test actual Ollama call (requires running server)"""
        client = LLMClient(provider="ollama", model="llama2")
        response = client.generate(
            system="You are brief",
            user="Say hello in one word"
        )
        
        assert isinstance(response, LLMResponse)
        assert len(response.content) > 0
