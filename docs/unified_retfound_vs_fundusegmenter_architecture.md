# Scientific Architectural Analysis: Unified RETFound (`RETFoundSegNet`) vs. `FunduSegmenter`

> **Scope & Purpose.** This report provides a formal architectural, information-theoretic, and computational comparison between **Unified RETFound** ([`RETFoundSegNet`](../models_seg.py#L800-L998)) and the reference **`FunduSegmenter`** architecture ([`FunduSegmenter`](../models_fundusegmenter.py#L878-L952), faithful to Zhao et al., *Translational Vision Science & Technology* 2026). All parameter counts, FLOPs, leaf-activation footprints, and step-0 perturbation norms reported herein are directly measured from the source implementations without empirical dataset benchmark numbers, isolating pure network design differences and scientific contributions.

---

## 1. Executive Summary & Task-Driven Architectural Motivation

`FunduSegmenter` was originally formulated to adapt the self-supervised retinal foundation model `RETFound_mae` (ViT-L/16, 24 Transformer blocks, $D=1024$) to **joint Optic Disc and Optic Cup (OD/OC) segmentation** in color fundus photographs via a four-stage pipeline: `PreAdapter -> AdapterBlock ViT -> SegmenterDecoder -> PostAdapter`. Geometrically, OD and OC structures are compact, low-curvature, convex anatomical blobs spanning roughly $50\text{–}150$ pixels in diameter across 3 semantic classes (background, disc, cup). Under that geometric regime, coarse stride-16 patch tokenization, 1D channel-only bottleneck adapters, a 3-channel dot-product class map at stride 16, and aggressive bicubic upsampling suffice because the target manifold is smooth and locally isotropic.

Transferring `FunduSegmenter` directly to **retinal vessel segmentation** exposes five structural pathologies rooted in the shift from convex blob segmentation to **1–2 px high-frequency curvilinear tubular networks**:

1. **Non-Zero, Sign-Restricted Step-0 Perturbation**: `FunduSegmenter`'s `PreAdapter` (post-`conv3` `ReLU` + $0.1$ residual gain) and `VitAdapter` (non-zero Gaussian initialization via `init_weights`) inject immediate uncalibrated drift into the frozen `RETFound_mae` feature manifold at optimization step $0$ (measured $8.58\%$ relative $L_2$ perturbation per Transformer block prior to QKV projection).
2. **Disjoint Patch-Boundary Discontinuities**: Non-overlapping $16\times 16$ linear patch projection severs sub-patch spatial continuity across tile seams, aliasing 1–2 px capillaries and bifurcations prior to self-attention.
3. **Absence of 2D Spatial/Tubular Inductive Bias inside PEFT Blocks**: `VitAdapter` performs purely token-wise 1D MLP mixing (`1024 -> 128 -> 1024`) before attention, offering no explicit local 2D neighborhood or multi-scale directional mixing across adjacent patches.
4. **Severe $1024:1$ Semantic Bottleneck Collapse in an Over-Parameterized Coarse Decoder**: `SegmenterDecoder` consumes `28.34M` trainable parameters (`79.7%` of all trainable parameters in `FunduSegmenter`) at stride 16, yet discards the entire $1024$-D decoded patch representation and passes only a **single scalar cosine-similarity channel** (`n_cls=1`) to `PostAdapter`—without decoder positional embeddings.
5. **Sub-Nyquist Skip Compression & Single-Shot Bicubic Low-Pass Smearing**: `PostAdapter` taps unnormalized ViT hidden states, compresses $1024 \to 64$ channels ($4\times$ below the $p^2 = 256$ spatial degrees of freedom of a $16\times 16$ patch), and applies fixed single-shot $16\times / 8\times / 4\times / 2\times$ bicubic interpolation that blurs thin capillary phase.

**Unified RETFound (`RETFoundSegNet`)** systematically resolves all five pathologies while preserving `FunduSegmenter`'s parameter-efficient adaptation paradigm (no parallel CNN encoder branch):

- **3.62× Fewer Trainable Parameters in `frozen` Mode**: `9,826,739` (`3.13%` of `313.54M` total) vs. `35,564,825` (`10.43%` of `341.09M` total).
- **8.0%–8.5% Fewer Total FLOPs Across Resolutions**: `1177.50` vs. `1286.74` GFLOPs at $592^2$, `1774.53` vs. `1936.29` GFLOPs at $704^2$, and `4442.92` vs. `4828.21` GFLOPs at $1008^2$ ($B=1$), while maintaining **virtually identical decoder FLOPs** (`137.94` vs. `138.13` GFLOPs at $592^2$) by replacing single-shot bicubic blurring with learned sub-pixel `PixelShuffle(2)` stages.
- **Exact Step-0 Identity Preservation ($\|\Delta\|_\infty = 0$)**: Zero-initialized output projections across `PreAdapter`, `PatchEmbedConvStem`, `SpaceAdapter`, `MLPAdapter`, and `LoRALinear` guarantee bit-exact preservation of pre-trained `RETFound` latent representations at initialization.

---

## 2. End-to-End Structural Diff & Tensor-Shape Trace

### 2.1 Component-by-Component Architectural Comparison (`RETFound_mae`, `frozen` Mode)

| Architectural Stage | `FunduSegmenter` ([models_fundusegmenter.py](../models_fundusegmenter.py#L1-L1114)) | Unified `RETFoundSegNet` ([models_seg.py](../models_seg.py#L1-L1046)) | Primary Structural Shift |
| :--- | :--- | :--- | :--- |
| **Input Pre-Adapter** | [`PreAdapter`](../models_fundusegmenter.py#L282-L303): `3->64->64->3`, `BN + ReLU`, post-`conv3` `ReLU`, learned $w_0=0.1\cdot\mathbf{1}_3$ | [`PreAdapter`](../models_seg.py#L174-L193): `3->32->32->3`, `GroupNorm(8) + GELU`, zero-init linear $1\times 1$ proj | Exact step-0 identity, unconstrained signed residual, batch-invariant norm |
| **Patch Tokenizer** | [`PatchEmbedding`](../models_fundusegmenter.py#L580-L603): non-overlapping $16\times 16$ Conv (`frozen` in `frozen` mode) | `timm` `patch_embed` (`unfrozen`) + zero-init [`PatchEmbedConvStem`](../models_seg.py#L195-L230) (`3->32->64->96->128->1024`, 4$\times$ stride-2 $3\times 3$ Conv, `GN + GELU`) | $31\times 31$ px overlapping receptive field ($15$ px patch overlap) before `_pos_embed` |
| **Backbone & In-Block PEFT** | [`AdapterBlock`](../models_fundusegmenter.py#L544-L578): pre-attention 1D [`VitAdapter`](../models_fundusegmenter.py#L415-L427) (`1024->128->1024`, $\sigma=0.02$ init) | [`AdaptedViTBlock`](../models_seg.py#L308-L347): post-attention [`SpaceAdapter`](../models_seg.py#L232-L291) ($r_s=48$, $3\times 3$ $d=1,2$ DWConv) + parallel $0.5\times$ [`MLPAdapter`](../models_seg.py#L293-L306) ($r_m=32$) | 2D multi-scale spatial mixing, prefix-safe reshaping, zero-init, $-36.6\%$ adapter params |
| **Grid & Positional Handling** | Square init (`pos_embed` $N+1$); `resize_pos_embed` on demand; `GS = H // 16` in decoder | `dynamic_img_size=True`; explicit `grid_hw=(gh, gw)` passed through all 24 blocks and decoder | Native rectangular / arbitrary aspect-ratio support without shape assumptions |
| **Intermediate Taps** | Raw block outputs `[5, 11, 17, 23]` (unnormalized, pre-`encoder.norm`) | Block outputs `[5, 11, 17, 23]` normalized by per-level `token_norms` (`4x LayerNorm(1024)`) | Stabilized cross-depth feature scales for skip fusion |
| **Transformer Decoder** | [`SegmenterDecoder`](../models_fundusegmenter.py#L787-L862): `2` blocks, `d=1024`, `16` heads, `d_ff=4096`, `1` class token, no dec PE; outputs `1`-ch map (`28.34M` params) | [`MaskTransformerDecoder`](../models_seg.py#L390-L478): `2` blocks, `d=192`, `6` heads, `mlp_ratio=2.0`, `4` query tokens, 2D sincos PE, `3x3` DWConv refine; outputs `192`-ch fused map (`0.91M` params) | Eliminates $1024:1$ bottleneck collapse; $31.3\times$ param reduction; multi-query vessel prototypes |
| **Skip Projection & Attention** | [`PostAdapter`](../models_fundusegmenter.py#L305-L413): `1x1` (`1024->64`) $\to$ single-shot bicubic (`16x,8x,4x,2x`) $\to$ `Conv(64)` $\to$ `CBAM(64, r=4)` | [`ProgressiveSkipProj`](../models_seg.py#L480-L539): `1x1` (`1024->256`) $\to$ $k\in\{1,2,3,4\}$ stages of [`PixelShuffle(2)` + `3x3 Conv-BN-GELU`] $\to$ `CBAM(r=4)` | $C_b=256=16^2$ sub-patch DoF preservation + learned progressive sub-pixel upsampling |
| **Upsampling Decoder** | `PostAdapter` progressive bicubic `2x` + `Conv(64)` (`uniform 64 ch`) across all 4 stages | [`PixelShuffleUpBlock`](../models_seg.py#L105-L124) (`up8->up4->up2->up1`), tapered channels `[128, 96, 64, 48]`, `Dropout2d(0.05)` at `up8, up4` | Learned sub-pixel upsampling + channel capacity matched to spatial resolution |
| **Supervision & Backbones** | Single stride-1 head (`outconv`); `RETFound_mae` only | `head_s1` + `aux_s2/s4/s8` deep supervision; supports `RETFound_mae` (ViT-L/16) & `RETFound_dinov2` (ViT-L/14) | Direct gradient flow into intermediate ViT taps; multi-backbone generality |

### 2.2 Tensor-Shape Trace ($X \in \mathbb{R}^{B \times 3 \times H \times W}$, Illustrated at $H=W=592$)

For a general input of shape $(B, 3, H, W)$, let $p$ denote patch size ($p=16$ for `RETFound_mae`) and $(g_h, g_w) = (H/p, W/p)$ the patch-grid dimensions (for $592\times 592$, $g_h = g_w = 37$ and $N = g_h g_w = 1369$).

| Stage / Tensor | `FunduSegmenter` Shape ($H=W=592$) | Unified `RETFoundSegNet` Shape ($H=W=592$) |
| :--- | :--- | :--- |
| Input & `PreAdapter` output | $(B, 3, 592, 592)$ | $(B, 3, 592, 592)$ |
| Tokenizer output (pre-`_pos_embed`) | $(B, 1369, 1024)$ (`PatchEmbedding` only) | $(B, 1369, 1024)$ (`patch_embed` $+$ `PatchEmbedConvStem`) |
| ViT sequence (with prefix `[CLS]`) | $(B, 1370, 1024)$ | $(B, 1370, 1024)$ |
| Intermediate taps $\{5, 11, 17, 23\}$ | $4 \times (B, 1369, 1024)$ (post-slice) | $4 \times (B, 1024, 37, 37)$ (post-`token_norms`) |
| Transformer Decoder input $\to$ output | $(B, 1369, 1024) \to (B, \mathbf{1}, 37, 37)$ | $(B, 1369, 1024) \to (B, \mathbf{192}, 37, 37)$ |
| Projected Skips $(s_8, s_4, s_2, s_1)$ | $x_{24}: (B, 64, 74, 74)$<br>$x_{18}: (B, 64, 148, 148)$<br>$x_{12}: (B, 64, 296, 296)$<br>$x_{6}: (B, 64, 592, 592)$ | `skip_s8`: $(B, 128, 74, 74)$<br>`skip_s4`: $(B, 96, 148, 148)$<br>`skip_s2`: $(B, 64, 296, 296)$<br>`skip_s1`: $(B, 48, 592, 592)$ |
| Upsampling Decoder $(d_8 \to d_4 \to d_2 \to d_1)$ | Uniform $(B, 64, \cdot, \cdot)$ at $(74^2, 148^2, 296^2, 592^2)$ | $(B, 128, 74^2) \to (B, 96, 148^2) \to (B, 64, 296^2) \to (B, 48, 592^2)$ |
| Output Logits | $(B, 1, 592, 592)$ | Main: $(B, 1, 592, 592)$; Aux (train): $s_2, s_4, s_8 \uparrow (B, 1, 592, 592)$ |

---

## 3. Tier-1 Scientific Contributions (Formal Analysis)

### 3.1 Exact Step-0 Identity-Preserving Residual Adaptation & Batch-Invariant Pre-Conditioning

#### Baseline Pathology in `FunduSegmenter`
When adapting a self-supervised foundation model (`RETFound_mae`, pre-trained on 1.6M retinal images) on small vessel segmentation datasets ($16\text{–}20$ training images), any uncalibrated perturbation injected into the forward pass at step $t=0$ shifts intermediate token distributions off the pre-trained manifold before the decoder has learned a coherent gradient signal. `FunduSegmenter` exhibits two distinct step-0 perturbations:

1. **Sign-Restricted, Non-Zero `PreAdapter` ([`models_fundusegmenter.py#L282-L303`](../models_fundusegmenter.py#L282-L303))**:
   $$X' = X + w \odot \text{ReLU}\!\big(\text{Conv}_{1\times 1}(g_{\text{BN+ReLU}}(X))\big), \quad w_0 = 0.1 \cdot \mathbf{1}_3.$$
   Because `conv3` is followed by `ReLU` and $w_0 = 0.1$, the perturbation is strictly **non-negative** ($X' \ge X$ everywhere) and non-zero at initialization, preventing negative contrast/illumination subtraction and altering the RGB statistics expected by `RETFound_mae`'s `patch_embed`. Furthermore, `BatchNorm2d` inside `PreAdapter` computes noisy batch statistics at small micro-batch sizes (e.g., $B=2$ at $1008\times 1008$).

2. **Non-Zero Pre-Attention `VitAdapter` ([`models_fundusegmenter.py#L415-L427`](../models_fundusegmenter.py#L415-L427), [`L568-L576`](../models_fundusegmenter.py#L568-L576))**:
   In `AdapterBlock`, `VisionTransformer.apply(init_weights)` initializes `VitAdapter`'s `linear1` ($1024 \to 128$) and `linear2` ($128 \to 1024$) with $W_1, W_2 \sim \mathcal{N}(0, \sigma^2)$, $\sigma = 0.02$. The attention input becomes:
   $$\tilde{u}^{(\ell)} = u^{(\ell)} + W_2^{(\ell)} \text{GELU}\!\big(W_1^{(\ell)} u^{(\ell)} + b_1^{(\ell)}\big) + b_2^{(\ell)}, \quad u^{(\ell)} = \text{LN}_1^{(\ell)}(x^{(\ell)}).$$
   For unit-variance LayerNorm outputs $u^{(\ell)}$ ($E[u_j^2] \approx 1$), $\text{Var}(W_1 u)_k = D \sigma^2 = 1024 \cdot (0.02)^2 = 0.4096$. Since $\mathbb{E}[\text{GELU}(z)^2] \approx 0.46 \cdot \text{Var}(z)$ around $\text{Var}(z) \approx 0.41$, the per-coordinate perturbation variance is:
   $$\text{Var}(\Delta_i) \approx r \sigma^2 \, \mathbb{E}[\text{GELU}(W_1 u)^2] \approx 128 \cdot 0.0004 \cdot (0.46 \cdot 0.4096) \approx 0.0096 \implies \frac{\|\Delta\|_2}{\|u\|_2} \approx 8\text{–}10\%.$$
   This random perturbation is injected **directly before QKV projection** in all 24 frozen Transformer blocks, compounding recursively across depth.

#### Unified RETFound Mechanism & Exact Step-0 Identity Theorem
Unified RETFound enforces **strict zero-initialization** on the linear output projection of every adapter branch (`PreAdapter`, `PatchEmbedConvStem`, `SpaceAdapter`, `MLPAdapter`, and `LoRALinear`) and replaces `BatchNorm2d` in the pre-backbone modules with batch-size-invariant `GroupNorm(8)`:

- **`PreAdapter` ([`models_seg.py#L174-L193`](../models_seg.py#L174-L193))**: $X' = X + W_{1\times 1} \, \phi_{\text{GN+GELU}}(X)$ with $W_{1\times 1} = \mathbf{0}, b_{1\times 1} = \mathbf{0}$, allowing unconstrained signed illumination/vessel-contrast residuals once trained, while guaranteeing $X' \equiv X$ at step $0$.
- **`PatchEmbedConvStem` ([`models_seg.py#L195-L230`](../models_seg.py#L195-L230))**, **`SpaceAdapter` ([`models_seg.py#L232-L291`](../models_seg.py#L232-L291))**, **`MLPAdapter` ([`models_seg.py#L293-L306`](../models_seg.py#L293-L306))**, and **`LoRALinear` ([`util/lora.py#L46-L49`](../util/lora.py#L46-L49))**: each terminates in a zero-initialized projection (`proj`, `fc2`, `lora_B`).

**Proposition (Exact Step-0 Manifold Preservation).** *At initialization ($t=0$), for any input $X \in \mathbb{R}^{B \times 3 \times H \times W}$, the forward token states $h_0^{(\ell)}(X)$ of `RETFoundSegNet` across all $\ell \in \{0, \dots, 23\}$ satisfy $h_0^{(\ell)}(X) \equiv h_{\text{RETFound}}^{(\ell)}(X)$ identically (up to floating-point associativity), regardless of `adaptation` mode (`frozen`, `lora`, `finetune`).*

#### Empirical Step-0 Perturbation Verification (CPU, `eval()`, `torch.manual_seed(0)`)

| Module | `FunduSegmenter` Step-0 $\|\Delta\|_\infty$ | `FunduSegmenter` Rel. $L_2$ ($\|\Delta\|_2 / \|x\|_2$) | Unified `RETFoundSegNet` Step-0 $\|\Delta\|_\infty$ |
| :--- | :---: | :---: | :---: |
| `PreAdapter` ($1\times 3\times 224\times 224$) | $3.505 \times 10^{-2}$ | $0.0047$ ($0.47\%$) | **$0.000 \times 10^0$** |
| `PatchEmbedConvStem` ($1\times 3\times 224\times 224$) | N/A | N/A | **$0.000 \times 10^0$** |
| In-Block Spatial/Token Adapter ($1\times 197\times 1024$) | $4.392 \times 10^{-1}$ (post-`init_weights`) | **$0.0858$ ($8.58\%$ per block)** | **$0.000 \times 10^0$** (`SpaceAdapter`) |
| In-Block FFN Adapter ($1\times 197\times 1024$) | N/A | N/A | **$0.000 \times 10^0$** (`MLPAdapter`) |

*(Note: Measured before `init_weights` was applied, standalone `VitAdapter` yielded $\|\Delta\|_\infty = 9.967 \times 10^{-1}$, rel. $L_2 = 20.25\%$; after `VisionTransformer.apply(init_weights)` with $\sigma=0.02$, it yields $8.58\%$ per block—matching the analytical derivation above.)*

---

### 3.2 Overlapping Sub-Patch Convolutional Tokenization (`PatchEmbedConvStem`)

#### Baseline Pathology in `FunduSegmenter`
In `FunduSegmenter` ([`models_fundusegmenter.py#L580-L603`](../models_fundusegmenter.py#L580-L603)), spatial tokenization is performed exclusively by `PatchEmbedding`, a single strided convolution with `kernel_size=16, stride=16`. Consequently, two pixels $(y, x)$ and $(y, x+1)$ straddling a $16\times 16$ patch boundary (e.g., $x = 15$ and $x = 16$) are projected into completely separate token vectors without shared local convolution weights. For 1–2 px retinal capillaries, a single pixel shift changes which patch owns the vessel energy, inducing severe **shift-variance and boundary aliasing** prior to layer 0.

#### Unified RETFound Mechanism & Receptive Field Analysis
Unified `ViTPyramid` augments `vit.patch_embed` with [`PatchEmbedConvStem`](../models_seg.py#L195-L230), injected immediately before positional embedding addition ([`models_seg.py#L698-L707`](../models_seg.py#L698-L707)):
$$T_0 = \text{PatchEmbed}(X') + \text{Conv}_{1\times 1}\!\big(f_{\text{stem}}(X')\big),$$
where $f_{\text{stem}}$ is a 4-stage cascaded $3\times 3$, stride-$2$ convolutional pyramid (`3 -> 32 -> 64 -> 96 -> 128`) with `GroupNorm(8)` and `GELU`. By recurrence for receptive field $R_k = R_{k-1} + (K_k - 1)\prod_{j=1}^{k-1} s_j$ with $K_k = 3, s_j = 2$:
$$R_1 = 3, \quad R_2 = 7, \quad R_3 = 15, \quad R_4 = 1 + 2(1 + 2 + 4 + 8) = \mathbf{31\text{ px}}.$$
Each stride-16 token produced by `PatchEmbedConvStem` therefore integrates a **$31\times 31$ px receptive field**, yielding a **$15\text{ px}$ spatial overlap** across adjacent $16\times 16$ patch seams. Because $T_0$ receives this continuous sub-patch phase representation *prior* to `_pos_embed`, all 24 Transformer layers operate on seam-continuous vessel representations. This inductive bias costs only `317,920` parameters (`0.10%` of total) and `2.23 / 3.15 / 6.45 GFLOPs` at $592^2 / 704^2 / 1008^2$.

---

### 3.3 Dual-Path 2D Multi-Scale Spatial-Inductive-Bias PEFT (`AdaptedViTBlock`)

#### Baseline Pathology in `FunduSegmenter`
`FunduSegmenter`'s [`AdapterBlock`](../models_fundusegmenter.py#L544-L578) inserts a single bottleneck MLP (`VitAdapter(1024, 128)`) *pre-attention* inside the residual query/key/value input:
$$x \leftarrow x + \text{DropPath}\!\Big(\text{Attn}\big(\text{LN}_1(x) + \text{VitAdapter}(\text{LN}_1(x))\big)\Big).$$
This design has two structural limitations for vascular topology: (1) `VitAdapter` operates strictly token-by-token (`nn.Linear`), carrying **zero 2D spatial inductive bias**—only global self-attention can exchange information across patches; and (2) placing the adapter *before* attention alters the pre-trained QKV projection distribution while leaving the high-capacity FFN (`1024 -> 4096 -> 1024`) completely unadapted.

#### Unified RETFound Mechanism & Formulation
[`AdaptedViTBlock`](../models_seg.py#L308-L347) wraps each `timm` ViT block in-place (preserving exact `blocks.{i}.*` checkpoint keys) with two orthogonal, zero-initialized, lower-rank adapters:

1. **Post-Attention Multi-Scale 2D [`SpaceAdapter`](../models_seg.py#L232-L291) ($r_s = 48$)**:
   Placed *after* `self.attn(self.norm1(x))` so frozen QKV projections remain undisturbed. After bottleneck projection $h = \text{GELU}(W_1 a) \in \mathbb{R}^{B \times (N_{\text{pfx}} + N) \times r_s}$, prefix tokens (`[CLS]`, $N_{\text{pfx}} = 1$) are explicitly split from spatial tokens, which are reshaped using the explicit rectangular grid `(gh, gw)` into $H_{\text{2D}} \in \mathbb{R}^{B \times r_s \times g_h \times g_w}$. Parallel depthwise convolutions with dilation $d \in \{1, 2\}$ mix local 2D patch neighborhoods:
   $$H'_{\text{2D}} = H_{\text{2D}} + \text{GELU}\!\Big(\text{GN}\big(\text{DWConv}_{3\times 3, d=1}(H_{\text{2D}}) + \text{DWConv}_{3\times 3, d=2}(H_{\text{2D}})\big)\Big).$$
   In image coordinates (at patch stride $16$), $d=1$ ($3\times 3$ patches) spans **$48\times 48$ px** and $d=2$ ($5\times 5$ patches) spans **$80\times 80$ px** *per Transformer layer*, encoding continuous tubular curvature and multi-scale bifurcation context across all 24 layers while preserving prefix-token isolation.

2. **Parallel Scaled [`MLPAdapter`](../models_seg.py#L293-L306) ($r_m = 32$, $\alpha = 0.5$)**:
   Runs in parallel with the frozen ViT FFN rather than sequentially modifying its input:
   $$x \leftarrow x + \text{DropPath}_2\big(\text{LS}_2(\text{MLP}(\text{LN}_2(x)))\big) + 0.5 \cdot \text{MLPAdapter}\big(\text{LN}_2(x)\big).$$

**Efficiency Gain**: Combining `SpaceAdapter` ($r_s=48$) and `MLPAdapter` ($r_m=32$) across 24 layers totals **`4,008,576` parameters** (`2,410,368 + 1,598,208`) vs. **`6,319,104` parameters** for `VitAdapter` ($r=128$)—a **36.6% parameter reduction** and **37.2% adapter FLOPs reduction** (`10.83G` vs. `17.24G` at $592^2$; `31.39G` vs. `49.95G` at $1008^2$) while adding 2D multi-scale spatial mixing and dual attention/FFN adaptation.

---

### 3.4 Resolving the 1-Channel Semantic Bottleneck via Compact Dense + Multi-Query Decoding (`MaskTransformerDecoder`)

#### Baseline Pathology in `FunduSegmenter`
`FunduSegmenter`'s [`SegmenterDecoder`](../models_fundusegmenter.py#L787-L862) adapts the Segmenter mask-transformer directly at full encoder width (`d_model=1024, n_heads=16, d_ff=4096, n_layers=2`):

1. **Severe Over-Parameterization on Small Datasets**: At `28,342,274` parameters (**79.7% of all trainable parameters in `FunduSegmenter`**) and `90.08–345.59 GFLOPs`, `SegmenterDecoder` concentrates nearly 80% of the trainable degrees of freedom into a stride-16 global sequence transformer when retinal vessel datasets contain only $16\text{–}20$ training images.
2. **Information-Theoretic Bottleneck Collapse ($1024 \to 1$)**: `SegmenterDecoder` projects decoded patch tokens $P \in \mathbb{R}^{B \times N \times 1024}$ and class embeddings $C \in \mathbb{R}^{B \times n_{\text{cls}} \times 1024}$ onto the unit hypersphere and outputs *only* the `SpatialMaskNorm`-normalized cosine similarity map $M \in \mathbb{R}^{B \times n_{\text{cls}} \times g_h \times g_w}$. For binary vessel segmentation ($n_{\text{cls}} = 1$), **every $16\times 16$ patch (256 pixels) is collapsed into a single scalar value** ($1024:1$ compression), discarding all orientation, caliber, branching, and phase information computed by the 28.34M-parameter decoder before `PostAdapter` ever sees it.
3. **No Decoder Positional Encoding**: `SegmenterDecoder` does not re-inject spatial positional encodings after `proj_dec`.

#### Unified RETFound Mechanism & Formulation
[`MaskTransformerDecoder`](../models_seg.py#L390-L478) redesigns the post-`vit.norm` decoder around three principles:

1. **Compact Width (`d_dec=192, n_heads=6, mlp_ratio=2.0, n_layers=2`)**: Reduces decoder parameters by **31.3×** (`905,864` vs. `28,342,274`) and decoder FLOPs by **11.1×–17.1×** (`5.26–31.10` vs. `90.08–345.59` GFLOPs). *(Codebase note: the class docstring at [`models_seg.py#L806`](../models_seg.py#L806) mentions `d_dec=256`, whereas the actual default constructor argument and executed architecture at [`L402`](../models_seg.py#L402) and [`L826`](../models_seg.py#L826) is `d_dec=192`.)*
2. **Parameter-Free 2D Sinusoidal Positional Embeddings ([`build_2d_sincos_pos_embed`](../models_seg.py#L365-L388))**: Injects exact $(g_h, g_w)$ 2D positional coordinates into projected patch tokens (`proj_dec`) without learned-embedding interpolation artifacts on arbitrary rectangular grids.
3. **Multi-Query Prototype Disentanglement & Dense-Plus-Similarity Fusion**: Replaces the single class token with $Q = 4$ learnable vessel queries (`cls_emb` $\in \mathbb{R}^{1 \times 4 \times 192}$), producing $4$ normalized similarity maps $M_2 \in \mathbb{R}^{B \times 4 \times g_h \times g_w}$ alongside spatially refined decoded patch features $P_{\text{2D}} + \text{DWConv}_{3\times 3}(P_{\text{2D}}) \in \mathbb{R}^{B \times 192 \times g_h \times g_w}$:
   $$Z_{\text{dec}} = \text{GELU}\!\Big(\text{BN}\big(\text{Conv}_{1\times 1}([P_{\text{2D}} + \text{DWConv}_{3\times 3}(P_{\text{2D}}),\; M_2])\big)\Big) \in \mathbb{R}^{B \times 192 \times g_h \times g_w}.$$
   Passing $192$ channels instead of $1$ scalar channel eliminates the $1024:1$ bottleneck collapse, giving the downstream upsampling decoder a **$192\times$ richer** stride-16 spatial-semantic representation.

---

### 3.5 Sub-Patch Capacity Preservation ($C_b = p^2 = 256$) & Progressive Sub-Pixel Multi-Scale Reconstruction

#### Baseline Pathology in `FunduSegmenter`
`FunduSegmenter`'s [`PostAdapter`](../models_fundusegmenter.py#L305-L413) exhibits three compounding spatial-reconstruction deficits:
1. **Unnormalized Multi-Depth Taps**: Extracts raw intermediate tokens from blocks `[5, 11, 17, 23]` *before* `encoder.norm` ([`models_fundusegmenter.py#L717-L718`](../models_fundusegmenter.py#L717-L718)), exposing downstream $1\times 1$ projections to uncalibrated depth-varying activation magnitudes.
2. **Sub-Nyquist Pre-Upsampling Compression ($1024 \to 64$)**: Immediately projects $1024 \to 64$ channels (`proj1..4`) at stride 16. Representing an arbitrary pixel-level binary pattern inside a $p \times p = 16 \times 16$ patch requires up to $p^2 = 256$ spatial basis coefficients per scalar field; compressing to $64 = p^2 / 4$ before upsampling creates a **$4\times$ rank bottleneck** that cannot losslessly encode arbitrary 1–2 px sub-patch vessel locations.
3. **Single-Shot High-Ratio Bicubic Low-Pass Filtering**: Upsamples the compressed 64-channel maps directly by $16\times$ (`x6`), $8\times$ (`x12`), $4\times$ (`x18`), and $2\times$ (`x24`) via fixed bicubic interpolation (`_safe_interpolate`, [`L374-L384`](../models_fundusegmenter.py#L374-L384)) *before* any spatial convolution. Bicubic interpolation acts as a fixed, isotropic low-pass kernel (with negative ringing side-lobes) that blurs high-frequency 1–2 px capillaries uniformly in all directions.

#### Unified RETFound Mechanism & Capacity Equivalence
Unified `RETFoundSegNet` replaces `PostAdapter` with a capacity-matched, learned sub-pixel multi-scale reconstruction pipeline ([`ProgressiveSkipProj`](../models_seg.py#L480-L539), [`PixelShuffleUpBlock`](../models_seg.py#L105-L124), [`models_seg.py#L912-L934`](../models_seg.py#L912-L934)):

1. **Per-Level Layer Normalization (`token_norms`)**: Four dedicated `nn.LayerNorm(1024)` modules normalize each tapped depth $\{5, 11, 17, 23\}$ prior to 2D reshaping ([`models_seg.py#L678-L680`](../models_seg.py#L678-L680), [`L724`](../models_seg.py#L724)).
2. **Capacity-Matched Bottleneck ($C_b = 256 = 16^2$)**: `ProgressiveSkipProj` projects $1024 \to 256$ via `1x1 Conv-BN-GELU`, preserving the full $16\times 16 = 256$ sub-patch spatial degrees of freedom prior to spatial expansion.
3. **Cascaded Learned Sub-Pixel Stages (`PixelShuffle(2)` + `3x3 Conv-BN-GELU` + `CBAM`)**: Each skip branch (`skip_s8`, `skip_s4`, `skip_s2`, `skip_s1`) executes $1, 2, 3, 4$ learned $2\times$ sub-pixel rearrangements (`1x1 Conv(c_in -> 4*c_out)` $\to$ `PixelShuffle(2)` $\to$ `3x3 Conv-BN-GELU`) followed by `CBAM(r=4)` channel-spatial gating. Unlike fixed bicubic interpolation, `PixelShuffle(2)` learns anisotropic channel-to-space phase mappings at every octave, while the post-shuffle $3\times 3$ convolution acts as a learned anti-aliasing filter.
4. **Resolution-Tapered Sub-Pixel Decoder (`PixelShuffleUpBlock`)**: `up8 -> up4 -> up2 -> up1` pairs learned `PixelShuffle(2)` upsampling with skip concatenation and `DoubleConv` across a resolution-tapered channel pyramid `[128, 96, 64, 48]` (allocating wider semantic capacity at coarse stride 8 and leaner channels at fine stride 1), contrasting `FunduSegmenter`'s uniform `64`-channel width.

**Compute-Neutral Spatial Upgrade**: Crucially, Unified's entire skip + upsampling decoder (`skip_s8..s1 + up8..up1 + head_s1`) requires **`137.94 / 195.07 / 399.91 GFLOPs`** at $592^2 / 704^2 / 1008^2$—**virtually identical ($-0.14\%$)** to `FunduSegmenter`'s `PostAdapter` (`138.13 / 195.33 / 400.45 GFLOPs`), proving that replacing $16\times$ bicubic blurring with learned progressive sub-pixel reconstruction incurs zero FLOPs penalty.

---

## 4. Tier-2 Principled Engineering & Stability Refinements

| Aspect | `FunduSegmenter` | Unified `RETFoundSegNet` | Engineering / Stability Impact |
| :--- | :--- | :--- | :--- |
| **Pre-Backbone Normalization & Activation** | `BatchNorm2d` + `ReLU` in [`PreAdapter`](../models_fundusegmenter.py#L253-L303) | `GroupNorm(8)` + `GELU` in [`PreAdapter`](../models_seg.py#L174-L193), [`PatchEmbedConvStem`](../models_seg.py#L195-L230), [`SpaceAdapter`](../models_seg.py#L232-L291) | Batch-size-invariant normalization at micro-batch $B=2$ ($1008^2$); smooth non-zero negative gradients |
| **Transformer LayerNorm Epsilon** | `nn.LayerNorm(dim)` default ($\epsilon = 10^{-5}$, [`L524`](../models_fundusegmenter.py#L524)) | `timm` MAE `eps = 1e-6` ([`L428`](../models_seg.py#L428), [`L679`](../models_seg.py#L679)) | Matches original `RETFound_mae` pre-training numerics |
| **Arbitrary / Rectangular Grid Support** | Square `pos_embed` init + `GS = H // 16` in [`SegmenterDecoder`](../models_fundusegmenter.py#L838) | `dynamic_img_size=True` + explicit `grid_hw=(gh, gw)` + explicit `target_sizes` alignment ([`L960-L965`](../models_seg.py#L960-L965)) | Native handling of non-square aspect ratios (e.g., STARE/DRIVE uncropped images) without shape mismatch |
| **Dead Parameter Hygiene** | Instantiates `n_cls=1000` `encoder.head` (`1,025,000` unused params, [`L662`](../models_fundusegmenter.py#L662)) | Instantiates `num_classes=0` (`Identity` head, [`L631`](../models_seg.py#L631)) | Eliminates `1.025M` dead parameters (`-0.3%` in `finetune` mode) |
| **Spatial & Token Regularization** | `Dropout(0.1)` in `SegmenterDecoder`; no spatial dropout in `PostAdapter` | `Dropout2d(0.05)` in coarse `up8`/`up4` ([`L922-L923`](../models_seg.py#L922-L923)); `drop_path=0.05` in `MaskTransformerDecoder` ([`L909`](../models_seg.py#L909)) | Regularizes high-capacity coarse feature fusion against small-sample overfitting |
| **Checkpoint Hygiene** | Loads `model` / `state_dict` for `RETFound_mae` only ([`L971-L1017`](../models_fundusegmenter.py#L971-L1017)) | [`load_retfound_backbone`](../models_seg.py#L541-L602): supports `teacher`/`model`/`state_dict`, remaps `backbone.` & SwiGLU `mlp.w12/w3`, validates non-adapter `blocks.*` keys | Unified safe loading across MAE and DINOv2 checkpoints with strict key verification |

---

## 5. Adaptation Generality, Multi-Backbone Extensibility & Deep Supervision

### 5.1 Tokenizer & Norm Unfreezing (`unfreeze_patch_embed=True`)
In `frozen` mode, `FunduSegmenter` freezes the entire encoder except `blocks.{i}.adapter` ([`models_fundusegmenter.py#L1082-L1088`](../models_fundusegmenter.py#L1082-L1088)), leaving `patch_embed` (`787,456` params) and `encoder.norm` (`2,048` params) static. In contrast, Unified `RETFoundSegNet` enables `unfreeze_patch_embed=True` by default ([`models_seg.py#L827`](../models_seg.py#L827), [`L861-L872`](../models_seg.py#L861-L872)), training `vit.patch_embed` and `vit.norm` under the lower adapter/LoRA learning rate group (`lr_lora`, [`main_segment.py#L209-L227`](../main_segment.py#L209-L227)). Scientifically, this allows the linear $16\times 16$ patch tokenizer to recalibrate its high-frequency edge filters toward green-channel retinal capillaries while keeping all 24 pre-trained attention/FFN blocks (`302.31M` params) locked. *(Note: as analyzed in Section 7.5, isolating this factor in ablations is critical when comparing against `FunduSegmenter`.)*

### 5.2 Unified PEFT & Full Fine-Tuning Modes (`frozen`, `lora`, `finetune`)
Both architectures are integrated into the same adaptation and differential learning-rate framework ([`util/lora.py`](../util/lora.py), [`main_segment.py#L183-L271`](../main_segment.py#L183-L271)):
- **`frozen`**: Trains only adapters, unfrozen tokenizer/norm (Unified), and decoder heads (`3.13%` Unified vs. `10.43%` `FunduSegmenter`).
- **`lora` (`r=16, alpha=16`)**: Wraps all `48` ViT attention linear layers (`attn.qkv`, `attn.proj` across 24 blocks) with zero-initialized [`LoRALinear`](../util/lora.py#L7-L65) (`+2,359,296` trainable params), yielding `3.86%` trainable in Unified vs. `11.04%` in `FunduSegmenter`.
- **`finetune`**: Unfreezes all ViT blocks with BEiT-style layer-wise LR decay (`layer_decay=0.75`) and automatic gradient checkpointing (`100.00%` trainable in Unified vs. `99.70%` in `FunduSegmenter` due to the frozen unused `encoder.head`).
- **Compact Checkpointing**: [`trainable_and_buffer_state_dict`](../util/lora.py#L109-L120) saves only `requires_grad=True` parameters and normalization buffers, keeping `frozen`/`lora` checkpoints compact instead of duplicating the `~1.2 GB` frozen ViT weights.

### 5.3 Multi-Backbone Generality (`RETFound_mae` vs. `RETFound_dinov2`)
`FunduSegmenter` is structurally hardcoded to ViT-L/16 (`patch_size=16`) `RETFound_mae` ([`models_seg.py#L1002-L1006`](../models_seg.py#L1002-L1006)). Unified `ViTPyramid` natively abstracts patch size and tokenizer dimensionality, supporting both `RETFound_mae` ($p=16$) and `RETFound_dinov2` (`vit_large_patch14_dinov2.lvd142m`, $p=14$, [`models_seg.py#L636-L645`](../models_seg.py#L636-L645)). At $p=14$, each patch covers $196$ pixels instead of $256$—providing **$1.31\times$ higher spatial token density** at `313,809,331` total / `9,642,419` trainable parameters (`3.07%` at $588\times 588$).

### 5.4 Multi-Scale Deep Supervision
Unified `RETFoundSegNet` attaches three $1\times 1$ auxiliary heads (`aux_s2, aux_s4, aux_s8`, `291` parameters total) to intermediate decoder stages `d2, d4, d8` ([`models_seg.py#L928-L933`](../models_seg.py#L928-L933), [`L982-L995`](../models_seg.py#L982-L995)). In [`VesselSegmentationLoss`](../util/seg_losses.py#L112-L269), auxiliary heads receive pixel-wise losses (`bce`, `dice`) weighted by `(0.5, 0.25, 0.125)`, while morphological/topological losses (`cldice`, `skelrec`) are restricted exclusively to the full-resolution stride-1 head (`include_topo=False` for `aux_list`, [`L261-L263`](../util/seg_losses.py#L261-L263)). This injects direct gradient supervision into `skip_s8/s4/s2` and intermediate ViT layers `{11, 17, 23}` without forcing coarse low-resolution feature maps to fit 1-px skeleton constraints. `FunduSegmenter` provides single-scale stride-1 supervision only.

---

## 6. Exact Computational & Complexity Profiling

> **Measurement Protocol.** Parameter counts were measured directly via `param.numel()` on instantiated PyTorch models. Forward FLOPs (`GFLOPs`, $10^9$ MAC-equivalent FLOPs) and uncheckpointed leaf-module output activation footprints (`MiB`, assuming `bfloat16` = 2 bytes/element) were profiled at batch size $B=1$ using PyTorch `FlopCounterMode` and leaf forward hooks on `meta` tensors (`eval()` mode, `RETFound_mae`, `num_classes=1`, `adaptation="frozen"`). Sub-module sums may differ from reported totals by $\le 0.01$ due to 2-decimal rounding.

### 6.1 Per-Module Parameter Breakdown (`RETFound_mae`, $592\times 592$, `frozen`)

| Component Group | Unified `RETFoundSegNet` Module | Unified Total / Trainable | `FunduSegmenter` Module | `FunduSegmenter` Total / Trainable |
| :--- | :--- | :---: | :--- | :---: |
| **Input Pre-Adapter** | `pre_adapter` | `10,307` / `10,307` | `pre_adapter` | `39,174` / `39,174` |
| **Conv Tokenizer Stem** | `patch_stem_adapter` | `317,920` / `317,920` | — | `0` / `0` |
| **Patch Embedding** | `vit.patch_embed` | `787,456` / `787,456` | `encoder.patch_embed` | `787,456` / `0` |
| **Pos Embed & `[CLS]`** | `pos_embed + cls_token` | `1,403,904` / `0` | `pos_embed + cls_token` | `1,403,904` / `0` |
| **24× Base ViT Blocks** | `vit.blocks[*]` (base) | `302,309,376` / `0` | `encoder.blocks[*]` (base) | `302,309,376` / `0` |
| **24× In-Block Adapters** | `SpaceAdapter` (`2,410,368`) + `MLPAdapter` (`1,598,208`) | `4,008,576` / `4,008,576` | `24x VitAdapter` | `6,319,104` / `6,319,104` |
| **Final & Tap Norms** | `vit.norm` (`2,048`) + `token_norms` (`8,192`) | `10,240` / `10,240` | `encoder.norm` | `2,048` / `0` |
| **Unused Class Head** | — (`num_classes=0`) | `0` / `0` | `encoder.head` (unused) | `1,025,000` / `0` |
| **Transformer Decoder** | `transformer_decoder` | `905,864` / `905,864` | `decoder` (`SegmenterDecoder`) | `28,342,274` / `28,342,274` |
| **Skip Projections** | `skip_s8` (`549,892`) + `s4` (`678,556`) + `s2` (`737,524`) + `s1` (`769,728`) | `2,735,700` / `2,735,700` | `post_adapter` (combined skip + up + head) | `864,273` / `864,273` |
| **Upsampling Decoder** | `up8` (`541,440`) + `up4` (`298,560`) + `up2` (`135,552`) + `up1` (`74,784`) | `1,050,336` / `1,050,336` | *(included in `post_adapter`)* | — |
| **Prediction Heads** | `head_s1` (`49`) + `aux_s2,s4,s8` (`291`) | `340` / `340` | *(included in `post_adapter`)* | — |
| **Total Model** | **`RETFoundSegNet`** | **`313,540,019` / `9,826,739` (`3.13%`)** | **`FunduSegmenter`** | **`341,092,609` / `35,564,825` (`10.43%`)** |

### 6.2 Adaptation Mode & Backbone Parameter Scaling

| Configuration | Unified `RETFoundSegNet` (Total / Trainable / %) | `FunduSegmenter` (Total / Trainable / %) | Trainable Ratio (`FunduSeg / Unified`) |
| :--- | :---: | :---: | :---: |
| `RETFound_mae`, `frozen` ($592^2$) | `313,540,019` / `9,826,739` (`3.13%`) | `341,092,609` / `35,564,825` (`10.43%`) | **3.62×** |
| `RETFound_mae`, `lora` ($r=16, 592^2$) | `315,899,315` / `12,186,035` (`3.86%`) | `343,451,905` / `37,924,121` (`11.04%`) | **3.11×** |
| `RETFound_mae`, `finetune` ($592^2$) | `313,540,019` / `313,540,019` (`100.00%`) | `341,092,609` / `340,067,609` (`99.70%`) | 1.00× |
| `RETFound_dinov2`, `frozen` ($588^2$) | `313,809,331` / `9,642,419` (`3.07%`) | Unsupported | N/A |

### 6.3 Multi-Resolution Forward FLOPs Breakdown ($B=1$, `GFLOPs`)

| Component | Unified @ `592×592` | `FunduSeg` @ `592×592` | Unified @ `704×704` | `FunduSeg` @ `704×704` | Unified @ `1008×1008` | `FunduSeg` @ `1008×1008` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pre_adapter` | `7.13` (`0.6%`) | `27.18` (`2.1%`) | `10.09` (`0.6%`) | `38.44` (`2.0%`) | `20.68` (`0.5%`) | `78.81` (`1.6%`) |
| `encoder` (total) | `1027.17` (`87.2%`) | `1031.35` (`80.2%`) | `1560.25` (`87.9%`) | `1566.16` (`80.9%`) | `3991.24` (`89.8%`) | `4003.36` (`82.9%`) |
| $\quad\llcorner$ Base 24× ViT + `patch_embed` | `1014.11` | `1014.11` | `1541.79` | `1541.79` | `3953.40` | `3953.40` |
| $\quad\llcorner$ `patch_stem_adapter` | `2.23` | `0.00` | `3.15` | `0.00` | `6.45` | `0.00` |
| $\quad\llcorner$ 24× In-Block Adapters | `10.83` (`6.52 + 4.31`) | `17.24` | `15.31` (`9.22 + 6.09`) | `24.37` | `31.39` (`18.90 + 12.49`) | `49.95` |
| `transformer_decoder` / `decoder` | **`5.26`** (`0.4%`) | `90.08` (`7.0%`) | **`9.13`** (`0.5%`) | `136.35` (`7.0%`) | **`31.10`** (`0.7%`) | `345.59` (`7.2%`) |
| `skip_s8..s1` (`2.69/6.87/14.42/31.16` @ 592) | `55.14` (`4.7%`) | — | `77.97` (`4.4%`) | — | `159.85` (`3.6%`) | — |
| `up8..up1 + head_s1` (`5.11/11.44/20.46/45.76/0.03` @ 592) | `82.80` (`7.0%`) | — | `117.10` (`6.6%`) | — | `240.06` (`5.4%`) | — |
| *Total Skip + Upsampling (`skip+up+head` vs. `post_adapter`)* | *`137.94`* (`11.7%`) | *`138.13`* (`10.7%`) | *`195.07`* (`11.0%`) | *`195.33`* (`10.1%`) | *`399.91`* (`9.0%`) | *`400.45`* (`8.3%`) |
| **Total Forward FLOPs** | **`1177.50`** | **`1286.74`** | **`1774.53`** | **`1936.29`** | **`4442.92`** | **`4828.21`** |
| **Relative Change ($\Delta$ FLOPs)** | **$-8.5\%$** | baseline | **$-8.4\%$** | baseline | **$-8.0\%$** | baseline |

### 6.4 Uncheckpointed Leaf-Activation Footprint ($B=1$, `bf16` `MiB`)

| Module Group | Unified @ `592×592` | `FunduSeg` @ `592×592` | Unified @ `704×704` | `FunduSeg` @ `704×704` | Unified @ `1008×1008` | `FunduSeg` @ `1008×1008` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pre_adapter` | `130.3` | `260.7` | `184.3` | `368.7` | `377.9` | `755.8` |
| `vit_pyramid` / `encoder` | `2195.8` | `1244.2` | `3104.6` | `1759.2` | `6363.0` | `3605.6` |
| `transformer_decoder` / `decoder` | `27.7` | `101.7` | `39.1` | `143.8` | `80.0` | `294.7` |
| `skip_s8..s1` (`8.7/28.8/82.6/244.0` @ 592) | `364.1` | — | `514.8` | — | `1055.6` | — |
| `up8..up1 + head_s1` (`14.7/44.1/107.0/320.9/0.7` @ 592) | `487.4` | — | `689.1` | — | `1412.7` | — |
| *Total Skip + Upsampling vs. `post_adapter`* | *`851.5`* | *`516.8`* | *`1204.0`* | *`730.8`* | *`2468.3`* | *`1498.2`* |
| **Total Leaf-Activation Memory (`MiB`)** | **`3205.2`** (`+50.9%`) | **`2123.4`** | **`4532.0`** (`+50.9%`) | **`3002.4`** | **`9289.3`** (`+50.9%`) | **`6154.2`** |

**Memory-Scaling Interpretation**: Without activation checkpointing, Unified stores `+50.9%` more leaf activations than `FunduSegmenter`, driven primarily by two sources: (1) `SpaceAdapter`'s parallel 2D depthwise convolutions + `GroupNorm` + `GELU` plus `MLPAdapter` across 24 ViT blocks (`2195.8` vs. `1244.2 MiB` at $592^2$), and (2) `skip_s1` + `up1` executing `PixelShuffle(2)` and full-resolution $3\times 3$ convolutions (`564.9 MiB` at $592^2$; `1637.6 MiB` at $1008^2$). Under `--grad_checkpointing` (the default for `train_seg_all.sh`), the `vit_pyramid` / `encoder` activation gap is recomputed on demand, leaving the high-resolution skip/upsampling activations (`+970.1 MiB` per image at $1008^2$) as the primary remaining VRAM trade-off.

---

## 7. Critical Scientific Appraisal: Trade-Offs, Potential Failure Modes & Ablation Protocol

An objective scientific evaluation must distinguish theoretical advantages from untested hypotheses and architectural trade-offs:

1. **Redundant Multi-Stage Skip Upsampling (`skip_s8..s1`)**: Unified instantiates four *independent* `ProgressiveSkipProj` pathways totaling $1 + 2 + 3 + 4 = 10$ sequential `PixelShuffle(2) + 3x3 Conv` stages. At $1008^2$, `skip_s1` and `up1` together account for `222.99 GFLOPs` and `1637.6 MiB` (`bf16`) per image. A shared lateral FPN or shared progressive upsampling trunk could potentially recover similar sub-pixel phase with substantially lower high-resolution activation memory.
2. **Sub-Pixel (`PixelShuffle`) Checkerboard / Phase Artifacts**: Without ICNR initialization or explicit anti-aliasing low-pass filtering inside `PixelShuffleUpBlock.up` (where `PixelShuffle(2) -> BN -> GELU` executes *before* `cat` and `DoubleConv`, [`models_seg.py#L110-L116`](../models_seg.py#L110-L116)), learned sub-pixel rearrangement risks periodic $2\times 2$ grid artifacts on homogeneous background regions early in training.
3. **Unconstrained Query Identifiability (`num_queries=4`)**: Unlike Mask2Former/DETR, where queries correspond to distinct object instances via Hungarian matching, `MaskTransformerDecoder`'s $4$ vessel queries receive **no orthogonality, diversity, or semantic-strata regularization**. It remains an open empirical question whether the $4$ similarity maps specialize into distinct calibers/orientations or collapse onto redundant linear combinations.
4. **Absence of a True Full-Resolution ($s=1$) Image Skip**: Unlike hybrid CNN-ViT baselines, Unified's stride-1 skip `s1` is reconstructed entirely from stride-16 ViT block-5 tokens (`blk5`). Although `PatchEmbedConvStem` ($R_4 = 31$ px) and `skip_bottleneck=256` ($=16^2$) preserve mathematical capacity, whether sub-pixel 1-px micro-vessels survive 6 Transformer self-attention/FFN layers without high-frequency attenuation relative to a shallow stride-1 image skip remains to be isolated experimentally.
5. **Tokenizer Unfreezing Confounder in `frozen` Comparisons**: In `frozen` mode, `RETFoundSegNet` trains `vit.patch_embed` and `vit.norm` (`789,504` params), whereas `FunduSegmenter` freezes both. Controlled comparisons must separate the effect of unfreezing `patch_embed`/`norm` from the structural innovations in Sections 3.1–3.5.

### Controlled Publication-Grade Ablation & Diagnostic Protocol

To isolate each scientific claim cleanly for peer-reviewed publication (holding dataset splits, optimizer, seed set, `enhance=false`, and `loss=bce,dice` strictly fixed):

| Run ID | Variant Specification | Scientific Hypothesis Tested |
| :--- | :--- | :--- |
| **A0** | Exact `FunduSegmenter` (`frozen`, `patch_embed` frozen) | Baseline reference architecture |
| **A1** | **A0** + Exact step-0 zero-init (`PreAdapter`, `VitAdapter`) & `GN/GELU` | Isolates step-0 manifold preservation & batch-invariant pre-conditioning (§3.1) |
| **A2** | **A1** + `PatchEmbedConvStem` | Isolates $31\times 31$ px overlapping tokenization across $16\times 16$ patch seams (§3.2) |
| **A3** | **A2** + `SpaceAdapter` ($r_s=48$) + parallel `MLPAdapter` ($r_m=32$) replacing `VitAdapter` | Isolates 2D multi-scale spatial mixing + dual-path PEFT at $-36.6\%$ adapter params (§3.3) |
| **A4** | **A3** + Compact `MaskTransformerDecoder` ($d=192$, 2D PE, $Q=4$, dense + similarity) | Isolates resolution of the $1024:1$ bottleneck collapse at $-96.8\%$ decoder params (§3.4) |
| **A5** | **A4** + `token_norms` + `ProgressiveSkipProj` ($C_b=256$) + `PixelShuffleUpBlock` | Isolates sub-patch capacity ($C_b \in \{64, 128, 256\}$) & progressive sub-pixel upsampling (§3.5) |
| **A6** | **A5** + Multi-scale deep supervision (`aux_s2, aux_s4, aux_s8`) | Isolates intermediate gradient flow into ViT pyramid taps (§5.4) |
| **A7** | **A6** + Unfrozen `patch_embed` & `vit.norm` (**Full Unified `RETFoundSegNet`**) | Isolates tokenizer unfreezing contribution cleanly from A0–A6 (§5.1) |

**Recommended Mechanistic Diagnostics (Beyond Aggregate Segmentation Scores)**:
1. **Query Cosine-Similarity & Specialization Matrix**: Measure pairwise cosine similarity and spatial activation correlation among the $Q=4$ `cls_map` outputs in `MaskTransformerDecoder` to test against query collapse.
2. **High-Frequency Radial Power Spectrum**: Compare the 2D FFT radial power spectral density of `skip_s1` ($48\times H\times W$) vs. `FunduSegmenter`'s bicubic `x6` ($64\times H\times W$) to quantify high-frequency capillary energy preservation.
3. **Step-0 Gradient & Early-Epoch Loss Trajectory**: Compare step-0–10 gradient norms and validation convergence stability between **A0** ($8.58\%$ per-block init drift) and **A1** ($0.0\%$ drift).
