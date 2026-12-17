> 666ghj/MiroFish 의 흐름(기사 → 에이전트 SNS 토론 → 예측)을 참고해 새로 작성한 경량 재구현(MiroFish-lite)입니다. 원본 MiroFish 코드는 포함하지 않습니다.
> 구성: `apps/01-mirofish/lite/` (서버·웹 화면·샘플 기사), `common/power-meter/` (전력 측정).
> 문서의 `rngd-host` 는 내 RNGD 서버의 ssh 별칭으로 바꿔 쓰세요.

# 실습 B — MiroFish 를 RNGD 로 (MiroFish-lite)

## 목표

- 기사 한 편을 넣으면 수십 명의 AI 에이전트가 가상 SNS 에서 논쟁하고, 그 결과로 미래를 "예측"하는 MiroFish 를 RNGD 에서 돌린다.
- 포팅은 `base_url` / `model` / `api_key` 세 줄로 끝난다는 것을 확인한다.
- 에이전트 앱이 만드는 부하(짧은 요청 수백 개가 동시에 몰림)에서 **출력 tokens/J** 를 잰다.

## 원본 MiroFish 와 무엇이 같고 무엇이 다른가

| 단계 | 원본 `666ghj/MiroFish` | MiroFish-lite (이 실습) |
|---|---|---|
| ① 시드 + 예측 질문 | 문서 업로드 + 자연어 요구사항 | 같음 (텍스트 붙여넣기) |
| ② 지식그래프 | 온톨로지만 우리 LLM 이 정하고, 개체·관계 추출은 **Zep Cloud** 가 한다 (`graph.set_ontology` → 에피소드 업로드, Zep 서버의 LLM 이 돈다) | RNGD LLM 이 직접 JSON 으로 추출 |
| ③ 페르소나 | 그래프 개체 → OASIS 프로필 (activity_level, sentiment_bias, stance, influence_weight) | 같은 필드. 개체 계정 + 일반 시민을 6명씩 배치로 동시 생성 |
| ④ 시뮬레이션 | camel-oasis 로 Twitter/Reddit 이중 플랫폼 | Twitter 형 단일 플랫폼. 라운드마다 활성 에이전트 전원이 동시에 행동(post/reply/repost/like/idle) |
| 신의 시점 변수 주입 | 있음 | 있음 (다음 라운드 모든 타임라인 최상단에 '속보') |
| 에이전트 기억 | Zep Cloud 그래프 메모리 | 에이전트별 인-프로세스 기억 리스트 (내 글, 받은 답글·공유, 입장 변화) |
| ⑤ 리포트·인터뷰 | ReportAgent (도구 호출 + 반성 루프) | 라운드 통계·상위 게시물·입장 변화로 리포트 1회 스트리밍, 에이전트 클릭 인터뷰 |

왜 Zep 을 뺐나: 원본은 `ZEP_API_KEY` 가 필수이고 `ZEP_API_URL`(자체 호스팅)을 **명시적으로 거부**한다 (`backend/app/config.py`).
그대로 쓰면 외부 키가 필요할 뿐 아니라 그래프 구축 추론이 Zep 서버에서 돌아서 **RNGD 전력 측정에서 빠진다**.
lite 는 모든 추론이 RNGD 엔드포인트 하나로 가도록 만들었다.

## 사전 준비

- RNGD 서버에서 furiosa-llm 이 OpenAI 호환으로 떠 있을 것 (아래 "서빙")
- 노트북에 [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- 서버에 직접 붙을 수 없으면 ssh 포워딩: `ssh -L 18000:localhost:8000 <rngd-host>`

## 서빙 (강사가 1회)

```bash
# RNGD 서버에서
furiosa-llm serve furiosa-ai/Qwen3-30B-A3B-Instruct-2507-FP8 --port 8000
curl -s localhost:8000/v1/models     # 모델 id 를 확인해 .env 의 LLM_MODEL_NAME 에 그대로 쓴다
```

**공용 엔드포인트로 바로 하기**: 강사가 나눠 준 `https://<your-endpoint>/v1` + 키를 `.env` 에 넣는다 (키는 `.env` 에만, 저장소·슬라이드에 올리지 말 것).
2026-10-09 기준 서빙 모델: `furiosa-ai/gpt-oss-120b`, `EXAONE-4.0-32B-FP8`, `K-EXAONE-236B-A23B-NVFP4A16`, `Qwen3-32B-FP8`, `Qwen3-VL-32B-Instruct`, `Qwen3-Embedding-8B`, `Qwen3-Reranker-8B`.
gpt-oss-120b 는 reasoning 모델이라 추론 토큰이 `max_tokens` 를 먹는다 → `LLM_REASONING_EFFORT=low` 필수 (안 주면 220 토큰을 전부 추론에 쓰고 `content: null` 로 끝난다).
공용 엔드포인트는 서버 전력을 볼 수 없으므로 tokens/J 는 "—" 로 나온다. 전력 비교는 직접 서빙하는 RNGD 서버에서 한다.

자체 서빙 모델 선택: MoE(활성 3B)라 짧은 요청을 많이 받는 데 유리한 Qwen3-30B-A3B 가 기본. gpt-oss-20b 로 바꿔 비교해 봐도 좋다 (JSON 출력 안정성 확인).

## 앱 설정 — 원본 MiroFish 대비 diff

```diff
 # .env
-LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
-LLM_API_KEY=sk-xxxxxxxx
-LLM_MODEL_NAME=qwen-plus
-ZEP_API_KEY=z_xxxxxxxx
+LLM_BASE_URL=http://localhost:18000/v1          # RNGD furiosa-llm
+LLM_API_KEY=dummy
+LLM_MODEL_NAME=furiosa-ai/Qwen3-30B-A3B-Instruct-2507-FP8
+POWER_BACKEND=rngd                              # 전력 오버레이 (선택)
+POWER_SSH=rngd-host
+POWER_DEVICES=0,1
```

## 실행

```bash
cd apps/01-mirofish
cp .env.example .env        # 위 diff 대로 고친다
uv run lite/server.py       # → http://localhost:7860
```

화면 순서:

1. **예시 1** (가상 기사: 서울대 AI 전면 허용 + 구술시험) 을 고르고 `지식그래프 만들기`
2. 에이전트 수 **48** → `에이전트 생성` (6명씩 8개 요청이 동시에 나간다)
3. 라운드 6, 동시 요청 64 (공용 엔드포인트면 32) → `시뮬레이션 ▶`
4. 라운드 3쯤에 오른쪽 "신의 시점" 에 변수 주입 — 예) `총장이 공청회 후 구술시험 비중을 20%로 낮추겠다고 발표`
5. 끝나면 `리포트 생성`, 군집의 점이나 타임라인 이름을 눌러 에이전트 인터뷰

## 실측 (2026-10-09, 공용 엔드포인트 gpt-oss-120b, reasoning low, 48명 × 6라운드, 동시 32)

| 단계 | 시간 |
|---|---|
| 지식그래프 (개체 12, 관계 20) | 19.7 s |
| 페르소나 48명 (8 요청 동시) | 12.4 s |
| 시뮬레이션 6라운드 (~190 요청) | 48.4 s — 요청 지연 p50 6.5 s, 출력 평균 ~350 tok/s |
| 리포트 / 인터뷰 1문 | 15.7 s / 2.0 s |

여론: 찬성 38→38%, 중립 31→21%, 반대 31→42%. 3라운드 뒤 "구술시험 비중 20% 로 축소" 를 주입했는데 오히려 반대가 늘었다 — 토론거리.

## 실측 2 (2026-10-09, 전용 파드 rngd-host RNGD ×4, gpt-oss-120b TP=32, 48명 × 6라운드, 동시 64)

```bash
# 파드에서 (백그라운드, 아티팩트는 공유 HF 캐시에 이미 있음 → 로딩 ~2분)
nohup setsid furiosa-llm serve furiosa-ai/gpt-oss-120b --port 8000 > ~/serve/gpt-oss-120b.log 2>&1 < /dev/null &
# 노트북에서
ssh -fN -L 18001:localhost:8000 rngd-host      # .env: LLM_BASE_URL=http://localhost:18001/v1, POWER_SSH=rngd-host
```

| 단계 | 시간 |
|---|---|
| 지식그래프 + 페르소나 48명 | 36 s |
| 시뮬레이션 6라운드 (191 요청, 동시 최대 40) | 72 s — 출력 25.2k tok, 353 tok/s, **0.72 tokens/J** (4장 평균 ~490 W, 유휴 ~160 W) |
| 리포트 | 20 s |
| 전체 설문 48명 동시 | 6.7 s |

tokens/J 는 앱이 요청을 처리 중일 때만 에너지를 적산한다 (유휴 전력으로 숫자가 깎이지 않게).

## 확인 포인트

- [ ] 오른쪽 위 모델 배지의 점이 초록색 (엔드포인트 연결됨)
- [ ] 라운드가 시작되면 **동시 요청** 수가 수십까지 올라간다 → 서버가 배치로 받는 장면
- [ ] 군집 화면에서 점들이 찬성↔반대 축으로 움직인다. 선 = 답글(파랑)/공유(초록)/좋아요(분홍)
- [ ] 변수를 주입한 라운드에서 차트의 평균 입장(흰 선)이 꺾이는가?
- [ ] 인터뷰한 에이전트가 자기가 쓴 글과 입장 변화를 기억하는가?

## 전력 측정

- 오른쪽 패널의 **출력 tokens/J = 출력 토큰 / ∫전력 dt** (시뮬레이션 시작 시 0 으로 리셋)
- 전력은 `common/power-meter/sampler.py` 가 0.5 초마다 보드 전력을 읽는다 (RNGD: `furiosa_smi_py`, GPU: NVML). 서버에 파일을 복사하지 않고 ssh stdin 으로 흘려보낸다.
- 시뮬레이션이 끝나면 `lite/runs/<시각>-<DEVICE_LABEL>.json` 에 요청 수·토큰·시간·에너지·tokens/J 가 저장된다 → GPU 에서 같은 설정(에이전트 수·라운드·동시 요청·모델)으로 한 번 더 돌려 비교표를 만든다.
- 공정성: 시뮬레이션은 확률적이라(활성화·temperature) 런마다 요청 수가 다르다. 비교는 총량이 아니라 **tokens/J** 와 **라운드당 시간**으로 한다.

## 트러블슈팅

| 증상 | 원인 / 해결 |
|---|---|
| 모델 배지 점이 빨강 | `LLM_BASE_URL` 확인. 포워딩이면 `curl localhost:18000/v1/models` |
| 404 model not found | `LLM_MODEL_NAME` 을 `/v1/models` 의 id 와 똑같이 |
| 로그에 "no JSON in model output" 다수 | 모델이 JSON 대신 설명을 붙임. temperature 를 낮추거나 `LLM_JSON_MODE=1`(서버가 structured output 을 지원할 때) |
| 라운드가 너무 느림 | 동시 요청을 서버 `max_num_seqs` 이하로. 에이전트 수를 24 로 |
| 전력: error … furiosa_smi_py | `POWER_PYTHON` 을 furiosa_smi_py 가 깔린 파이썬으로 (예: `/home/<user>/.venv/bin/python`) |
| 전력: error … Permission denied | `POWER_SSH` 별칭으로 비밀번호 없이 ssh 되는지 `ssh <별칭> true` 로 확인 |

## 과제 아이디어

- 같은 시드로 에이전트 24 / 48 / 96 명을 돌려 tokens/J 가 동시성에 따라 어떻게 변하는지 그려 보기
- Qwen3-30B-A3B ↔ gpt-oss-20b ↔ EXAONE-4.0-32B 로 바꿔 예측 리포트가 달라지는지 보기 (한국어 여론은 EXAONE?)
- 원본 MiroFish 에 Zep 대신 Graphiti(로컬) 를 붙여 전체 파이프라인을 RNGD 로 옮기기 (실습 ③ LightRAG/Graphiti 와 연결)
