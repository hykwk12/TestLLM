from llama_cpp import Llama

MODEL_PATH = r"C:\classicrag\models\Yi-1.5-9B-Chat-Q5_K_M.gguf"

print("모델 로딩 중...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_batch=256,
    n_threads=8,   # CPU 코어 수에 맞게 조절해도 됨
)

res = llm(
    "요약: 바람처럼 짧게.",
    max_tokens=64,
    temperature=0.7,
)

print("\n=== 모델 응답 ===")
print(res["choices"][0]["text"].strip())
