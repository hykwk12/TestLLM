from llama_cpp import Llama

print("Start LLM Sequence...")

MODEL_PATH = r"C:\classicrag\models\Yi-1.5-9B-Chat-Q5_K_M.gguf"

print("Model Path: {MODEL_PATH}")
print("모델 로딩 중...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_batch=512,    # GPU면 512까지 올려도 보통 괜찮음
    n_threads=8,    # CPU 스레드 수
    n_gpu_layers=-1 # 가능한 모든 레이어를 GPU로 올리기
)

res = llm(
    "요약: 바람처럼 짧게.",
    max_tokens=64,
    temperature=0.7,
)

print("\n=== 모델 응답 ===")
print(res["choices"][0]["text"].strip())
