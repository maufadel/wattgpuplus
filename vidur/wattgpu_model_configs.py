# Auto-generated Vidur model configs for WattGPU dense models.
# APPEND this to vidur/config/model_config.py (Llama2ModelConfig must be in scope).
# Vidur resolves models by get_name(); get_all_subclasses auto-discovers these.


# --- WattGPU dense models (auto-generated from HF configs) ---

@dataclass
class WG_meta_llama_Llama_2_13b_chat_hf(Llama2ModelConfig):
    num_layers: int = 40
    num_q_heads: int = 40
    num_kv_heads: int = 40
    embedding_dim: int = 5120
    mlp_hidden_dim: int = 13824
    max_position_embeddings: int = 4096
    use_qkv_bias: bool = False
    vocab_size: int = 32000
    rope_theta: float = 10000.0

    @staticmethod
    def get_name():
        return "meta-llama/Llama-2-13b-chat-hf"

@dataclass
class WG_meta_llama_Llama_3_1_8B_Instruct(Llama2ModelConfig):
    num_layers: int = 32
    num_q_heads: int = 32
    num_kv_heads: int = 8
    embedding_dim: int = 4096
    mlp_hidden_dim: int = 14336
    max_position_embeddings: int = 131072
    use_qkv_bias: bool = False
    vocab_size: int = 128256
    rope_theta: float = 500000.0

    @staticmethod
    def get_name():
        return "meta-llama/Llama-3.1-8B-Instruct"

@dataclass
class WG_meta_llama_Llama_3_2_3B_Instruct(Llama2ModelConfig):
    num_layers: int = 28
    num_q_heads: int = 24
    num_kv_heads: int = 8
    embedding_dim: int = 3072
    mlp_hidden_dim: int = 8192
    max_position_embeddings: int = 131072
    use_qkv_bias: bool = False
    vocab_size: int = 128256
    rope_theta: float = 500000.0

    @staticmethod
    def get_name():
        return "meta-llama/Llama-3.2-3B-Instruct"

@dataclass
class WG_mistralai_Mistral_7B_Instruct_v0_3(Llama2ModelConfig):
    num_layers: int = 32
    num_q_heads: int = 32
    num_kv_heads: int = 8
    embedding_dim: int = 4096
    mlp_hidden_dim: int = 14336
    max_position_embeddings: int = 32768
    use_qkv_bias: bool = False
    vocab_size: int = 32768
    rope_theta: float = 1000000.0

    @staticmethod
    def get_name():
        return "mistralai/Mistral-7B-Instruct-v0.3"

@dataclass
class WG_microsoft_phi_4(Llama2ModelConfig):
    num_layers: int = 40
    num_q_heads: int = 40
    num_kv_heads: int = 10
    embedding_dim: int = 5120
    mlp_hidden_dim: int = 17920
    max_position_embeddings: int = 16384
    use_qkv_bias: bool = False
    vocab_size: int = 100352
    rope_theta: float = 250000.0

    @staticmethod
    def get_name():
        return "microsoft/phi-4"

@dataclass
class WG_Qwen_Qwen2_5_3B_Instruct(Llama2ModelConfig):
    num_layers: int = 36
    num_q_heads: int = 16
    num_kv_heads: int = 2
    embedding_dim: int = 2048
    mlp_hidden_dim: int = 11008
    max_position_embeddings: int = 32768
    use_qkv_bias: bool = True
    vocab_size: int = 151936
    rope_theta: float = 1000000.0

    @staticmethod
    def get_name():
        return "Qwen/Qwen2.5-3B-Instruct"

@dataclass
class WG_Qwen_Qwen2_5_0_5B_Instruct(Llama2ModelConfig):
    num_layers: int = 24
    num_q_heads: int = 14
    num_kv_heads: int = 2
    embedding_dim: int = 896
    mlp_hidden_dim: int = 4864
    max_position_embeddings: int = 32768
    use_qkv_bias: bool = True
    vocab_size: int = 151936
    rope_theta: float = 1000000.0

    @staticmethod
    def get_name():
        return "Qwen/Qwen2.5-0.5B-Instruct"

@dataclass
class WG_Qwen_Qwen2_5_7B_Instruct(Llama2ModelConfig):
    num_layers: int = 28
    num_q_heads: int = 28
    num_kv_heads: int = 4
    embedding_dim: int = 3584
    mlp_hidden_dim: int = 18944
    max_position_embeddings: int = 32768
    use_qkv_bias: bool = True
    vocab_size: int = 152064
    rope_theta: float = 1000000.0

    @staticmethod
    def get_name():
        return "Qwen/Qwen2.5-7B-Instruct"

@dataclass
class WG_Qwen_Qwen3_14B(Llama2ModelConfig):
    num_layers: int = 40
    num_q_heads: int = 40
    num_kv_heads: int = 8
    embedding_dim: int = 5120
    mlp_hidden_dim: int = 17408
    max_position_embeddings: int = 40960
    use_qkv_bias: bool = False
    vocab_size: int = 151936
    rope_theta: float = 1000000.0

    @staticmethod
    def get_name():
        return "Qwen/Qwen3-14B"

@dataclass
class WG_deepseek_ai_deepseek_llm_7b_chat(Llama2ModelConfig):
    num_layers: int = 30
    num_q_heads: int = 32
    num_kv_heads: int = 32
    embedding_dim: int = 4096
    mlp_hidden_dim: int = 11008
    max_position_embeddings: int = 4096
    use_qkv_bias: bool = False
    vocab_size: int = 102400
    rope_theta: float = 10000.0

    @staticmethod
    def get_name():
        return "deepseek-ai/deepseek-llm-7b-chat"
