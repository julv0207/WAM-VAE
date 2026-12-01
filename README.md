# WAM-VAE

WAM-VAE(Wavelet-Guided Adaptive Multi-Resolution Variational AutoEncoder)는 44.1 kHz 모노 파형을 시간축의 64차원 Gaussian latent로 압축하고 복소 스펙트럼을 통해 복원한다. 각 시간 프레임과 주파수 대역에서 고정 wavelet 특징을 이용해 세 STFT 해상도의 혼합 비율을 학습한다. 기본 모델의 파라미터 수는 44,931,938개다.

## A6000 6장에서 첫 학습 실행

단일 Linux 호스트에서 저장소 루트를 작업 디렉터리로 사용한다. 개발 환경은 Python 3.10, PyTorch 2.9.1+cu128이다. 서버 드라이버와 호환되는 CUDA용 PyTorch를 설치한 환경에서 다음을 실행한다.

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
```

**1. 데이터 경로 지정.** 다섯 배포본의 공통 상위 디렉터리를 지정한다. 기본값은 저장소의 상위 디렉터리다.

```bash
export WAM_DATA_ROOT=/mnt/audio
```

| 데이터셋 | 공통 디렉터리 아래의 기본 경로 | 분할 및 식별 자료 |
| --- | --- | --- |
| NC AI | `NC_AI_data/SFX/` | `NC_AI_data/prosoundeffect_split_info.json` |
| FSD50K | `FSD50k/` | `FSD50K.ground_truth/{dev,eval}.csv`, `FSD50K.{dev,eval}_audio/` |
| BSD35K-CS | `BSD35K-CS/audio/` | 배포 파일명에 있는 Freesound ID |
| FoleySet | `FoleySet/FoleySet/audio/` | `FoleySet/FoleySet/metadata/foleyset_metadata.csv` |
| MAESTRO | `MAESTRO/maestro-v3.0.0/` | 해당 디렉터리의 `maestro-v3.0.0.csv` |

배치가 다르면 기본 YAML의 `data.roots`와 `data.foley_metadata`에 각 위치를 지정한다. 절대 경로도 사용할 수 있다. [기본 설정](configs/notion.yaml)

**2. 전처리.** 전체 원본에서 새 `prepared/`를 한 번 생성하고 분할과 PCM 체크섬을 검증한다. 기준 코퍼스의 전처리 PCM 용량은 약 238 GB이며, 파일시스템과 전처리 작업 공간이 추가로 필요하다. 이미 같은 설정으로 생성한 전처리본이 있으면 해당 경로를 학습 명령의 `--data`에 전달한다.

```bash
python -m wam.data --out prepared --workers 24
python -m wam.verify_release --data prepared --workers 24
```

**3. 분산 학습.** 아래 명령은 A6000 6장, GPU당 배치 4, gradient accumulation 1, 유효 배치 24로 100 epoch를 실행한다. W&B 로그인 후 rank 0에서 온라인 지표를 기록한다. 로컬 기록은 온라인 overlay를 생략해 선택한다.

```bash
wandb login
torchrun --standalone --nproc-per-node=6 -m wam.train \
  --overlay configs/a6000-6gpu.yaml --overlay configs/wandb-online.yaml \
  --data prepared --output-dir runs/first
```

새 실행에는 새 출력 경로를 지정한다. 다른 GPU 구성에서는 `--nproc-per-node`와 `train.world_size`를 GPU 개수에 맞춘다. 유효 배치는 GPU 개수 × `batch_per_rank` × `accumulation`이다. 기본 YAML은 3 × 8 × 1이며 overlay는 명령행 순서대로 적용한다. [6-GPU 설정](configs/a6000-6gpu.yaml)

**4. 재개와 최종 평가.** 같은 학습 명령 끝에 `--resume`을 추가하면 완료된 epoch의 `last.pt`에서 이어간다. 재개 시 설정, world size, 데이터 경로와 전처리 지문이 일치해야 한다. 체크포인트에는 모델, AdamW, scheduler, epoch·update 번호, rank별 난수 상태, validation 지표와 W&B run ID가 들어간다. 최종 test는 선택한 체크포인트의 posterior mean으로 전체 길이 파형을 복원한다.

```bash
python -m wam.evaluate --checkpoint runs/first/best.pt --data prepared --device cuda
```

## 데이터와 시간 해상도

허용 입력 rate는 44.1·48·96·192 kHz다. 다채널은 채널 평균으로 모노화하고 FIR polyphase로 44.1 kHz에 맞춘다. 일반 파일은 앞에서 최대 442,368 samples를 저장한다. MAESTRO는 한 녹음에서 겹치지 않는 완전 구간을 최대 10개까지 균등 배치한다. 한 구간보다 짧은 오디오는 로딩 시 오른쪽을 0으로 채우고 유효 길이를 전달한다.

| 용도 | 입력 samples | 시간 | STFT frames | Latent shape |
| --- | ---: | ---: | ---: | --- |
| 학습·validation | 65,536 | 1.486초 | 256 | [B, 32, 64] |
| 최종 test | 442,368 | 10.031초 | 1,728 | [B, 216, 64] |

분할 단위는 원본 녹음 그룹이다. 공식 원본 ID, 확인된 파생본, 비무음 유효 PCM 전체가 동일한 원본을 연결하고 그룹마다 test → validation → train 순으로 공식 배정을 확정한다. 공식 배정이 없는 그룹은 seed 42로 정렬해 90/5/5로 분할한다. Freesound의 불확실한 740개 비교 쌍은 같은 split에 유지한다. 기준 NC AI 코퍼스에는 확보된 99,120개를 사용한다. 전처리 결과에는 원본 경로, split 변경, 미지원 rate, 누락 공식 파일과 PCM 체크섬이 기록된다.

학습은 epoch마다 각 행의 유효 구간에서 하나의 random crop을 뽑는다. 유효 파형의 peak를 20 log₁₀(max |x|) dBFS로 계산하고 −60 dBFS 미만이면 다른 학습 행에서 최대 8회 재시도한다. 모든 후보가 기준 미달이면 해당 행과 마지막 peak를 오류로 보고한다. crop 위치와 대체 후보는 seed·epoch·행 경로로 결정한다. Validation은 고정 중앙 crop, test는 전체 전처리 구간을 사용한다.

## 모델 구조

1. **다중 해상도 STFT encoder.** FFT 512·1,024·2,048의 periodic Hann 창을 hop 256, 첫 중심 128 samples에 정렬한다. 창 합으로 정규화하고 위상을 보존하면서 magnitude에 지수 0.5를 적용한다. 각 해상도의 실수·허수 채널은 독립적인 ConvNeXt V1 2D branch로 들어간다. 세 stage의 채널은 32·64·128, 블록 수는 2·2·4다. 주파수축 총 stride는 branch별 2·2·4다. 물리 주파수 기준 24개 대역 안에서 bin 순서를 보존해 대역별 128차원 특징으로 투영한다.
2. **Wavelet routing.** 고정 analytic Generalized Morse Wavelet(γ=3, β=6, 시간대역폭 18)을 250–22,000 Hz의 로그 간격 48개 scale에 적용한다. 양 끝에 2,048 samples를 패딩한다. 복소 CWT로부터 log magnitude, magnitude 변화량, 국소 에너지 대비를 구하고 256-sample cell마다 각각 평균·최댓값·최댓값을 집계한다. 필터 power의 대역별 중첩량으로 STFT와 같은 24개 대역에 투영한다.
3. **해상도별 cross-attention.** 각 시간·대역에서 routing encoder의 출력이 query가 되고, 해상도 embedding을 더한 세 STFT 특징이 key와 value가 된다. 4 heads × 64차원에서 정규화한 Q와 K의 내적으로 점수를 구한 뒤 세 해상도 축에 softmax를 적용한다. 가중합한 특징을 결합해 프레임당 512차원으로 투영한다.
4. **Gaussian bottleneck.** ConvNeXt1D encoder의 세 stage는 각각 커널 7 블록 2개와 stride 2 convolution으로 시간축을 줄인다. 출력의 평균과 log variance에서 학습 시 재매개변수화로 z를 샘플링한다. Latent 한 프레임은 파형 2,048 samples에 대응하며, 모노 입력 대비 scalar 압축률은 32배다.
5. **복소 iSTFT decoder.** z를 512차원으로 투영한 뒤 Linear → temporal PixelShuffle ×2 → ConvNeXt1D를 세 번 적용한다. 출력 head는 1,024-point FFT의 513개 bin에 대해 실수부와 허수부를 예측한다. DC·Nyquist 허수부를 0으로 두고 magnitude 역압축, iFFT, 창 제곱합으로 정규화한 overlap-add를 거쳐 파형을 복원한다. 시간축은 입력에서 계산하며 출력은 원래 입력 길이에 맞춘다. [모델](wam/model.py) · [신호 변환](wam/signal.py)

## 목적함수와 모델 선택

학습 loss는 **waveform L1 + MR-STFT + 0.0001 × KL**이다. MR-STFT는 (FFT, hop) = (512, 128), (1,024, 256), (2,048, 512)에서 spectral convergence와 log-magnitude L1을 더한 뒤 세 해상도에서 평균한다. 유효 target magnitude RMS가 ε=10⁻⁷ 이하인 해상도의 spectral convergence는 0이다. KL은 대각 Gaussian posterior와 표준정규 prior 사이에서 계산한다. 파형·STFT·latent별 유효 구간 마스크를 적용한 뒤 예제 단위로 평균한다. [손실함수](wam/loss.py)

AdamW의 LR은 10⁻⁴, β는 (0.9, 0.999), weight decay는 10⁻³이다. BF16 mixed precision을 사용하며 gradient norm은 1.0으로 제한한다. 첫 2,000 optimizer updates에 선형 warmup을 적용한다. 이후 validation 점수에 따라 ReduceLROnPlateau(patience 3, factor 0.5, 최소 LR 10⁻⁶)가 학습률을 조절한다. 첫 학습의 종료 시점은 100 epoch이며 조기 종료는 꺼져 있다.

매 epoch 모든 validation crop을 한 번 복원한다. 유효 peak ≥ −60 dBFS인 예제의 평균 L1 + MR-STFT가 LR scheduler와 best checkpoint의 공통 점수다. 기존 최저점보다 0.0001을 초과해 개선되면 `best.pt`를 갱신한다. W&B의 `validation/reconstruction`은 이 선택 평균, `validation/full_reconstruction`은 무음을 포함한 전체 평균이다. `validation/examples_excluded`는 기준 미달 수다. 학습 지표에는 항별 loss, LR, clipping 전 gradient norm, 무음 거부율 및 처리량이 포함된다. [학습 루프](wam/train.py)

## 참고 구현

ConvNeXt V1의 블록 구성은 Meta 구현, 복소 스펙트럼 합성은 EAR-VAE2, VAE 학습 및 무음 peak 판정은 Stable Audio Tools를 참고했다. GMW의 복소 계수는 ssqueezepy와 수치 대조했다. [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) · [EAR-VAE2](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE2) · [Stable Audio Tools](https://github.com/Stability-AI/stable-audio-tools) · [ssqueezepy](https://github.com/OverLordGoldDragon/ssqueezepy)

### 비유한 학습 update 처리

각 rank는 backward 전에 예제별 loss를 검사한다. 한 rank에서라도 비유한 값이 나오면 모든 rank가 해당 누적 그룹을 폐기하고 다음 그룹으로 진행한다. Gradient의 FP32 norm이 비유한 경우에는 clipping 전 FP64로 다시 계산한다. FP64 norm이 유한하면 기존 한도 1.0으로 클리핑하고, 비유한 경우에는 해당 update를 제외한다. 제외 시 AdamW와 optimizer update 번호를 유지한다. W&B의 `train/skipped_updates`는 누적 제외 횟수다.

체크포인트 디렉터리의 `numerics/`에 실패 당시 모델 가중치와 rank별 실제 crop, 원본 식별자, 시작 위치, 유효 길이, 예제별 loss, μ·log variance 및 샘플링 직전 난수 상태를 저장한다. 연속 제외 횟수가 `train.max_consecutive_skipped_updates`(기본 3)에 도달하면 진단 자료를 기록하고 중단한다.
