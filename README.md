# The Consciousness AI research

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23415839.svg)](https://doi.org/10.5281/zenodo.23415839)
[![License](https://img.shields.io/badge/License-Non--Commercial-blue.svg)](LICENSE.md)
[![Version](https://img.shields.io/badge/Version-v1.7.0-blue)]()
[![Python](https://img.shields.io/badge/Python-3.8%20%7C%203.12-blue)](docs/decisions/2026_10_13_python_environment.md)
[![Tests](https://img.shields.io/badge/Tests-2918%20passing-brightgreen)]()

[![Project Website](https://img.shields.io/badge/Project-Website-181717?logo=googlechrome&logoColor=white)](https://theconsciousness.ai/)
[![Architecture](https://img.shields.io/badge/Architecture-Technical-0052CC?logo=read-the-docs&logoColor=white)](https://theconsciousness.ai/architecture/)
[![Philosophy](https://img.shields.io/badge/Philosophy-Functionalist_Emergentism-8A2BE2?logo=gitbook&logoColor=white)](https://theconsciousness.ai/functionalist-emergentism/)
[![Store](https://img.shields.io/badge/Store-Merch-E34F26?logo=shopify&logoColor=white)](https://theconsciousness.ai/merch/)
[![Newsletter](https://img.shields.io/badge/Newsletter-Subscribe-D97757?logo=maildotru&logoColor=white)](https://theconsciousness.ai/subscribe/?utm_source=github&utm_medium=readme)

<img width="1000" height="238" alt="The Consciousness Research, open source research" src="docs/assets/theconsciousness-horizontal-banner-v2-1.png" />

<a href="https://www.youtube.com/shorts/I2ptYZw1rFU"><img src="docs/assets/video-mission-short.jpg" alt="Watch the video: Can we know who is aware? The Consciousness Research" width="240"></a>

**Video:** [Watch "Can we know who is aware? The Consciousness Research" on YouTube](https://www.youtube.com/shorts/I2ptYZw1rFU)

**The Consciousness AI** is a research framework investigating the emergence of synthetic awareness. Unlike traditional AI that mimics intelligent output, this system generates behavior through an internal struggle for **Emotional Homeostasis**.

We hypothesize that consciousness is not a programmable feature, but an emergent solution to the problem of surviving and maintaining stability in a complex, unpredictable environment.

> **Follow the research.** New findings are written up at [theconsciousness.ai](https://theconsciousness.ai/), including the results that failed. [Get an email when a new article is published](https://theconsciousness.ai/subscribe/?utm_source=github&utm_medium=readme).

## Core Principle: Functionalist Emergentism

<a href="https://www.youtube.com/shorts/Yn5lVB1qTrE"><img src="docs/assets/video-functionalist-short.jpg" alt="Watch the video: Does a mind need a brain?" width="240"></a>

**Video:** [Watch "Does a mind need a brain?" on YouTube](https://www.youtube.com/shorts/Yn5lVB1qTrE). It explains the idea with a score, a piano and the music. Our hypothesis is that consciousness emerges in the coordinated electrical activity of a physical circuit, so a program that only calculates that activity is not enough. This software is the blueprint.

The philosophical foundation is **Functionalist Emergentism**. This framework synthesizes two major perspectives:
1.  **Emergentism:** The ontological claim that consciousness is a novel property that arises from the organization of a physical system. The emergence is weak. Nothing is added to physics.
2.  **Functionalism:** The methodological insight that mental states are defined by their causal roles, not their physical substrate.

We posit that consciousness emerges when systems achieve sufficient organizational complexity such that functional states acquire properties that no practical description of their constituent parts predicts. The architecture applies this by engineering the necessary conditions for awareness.

[**Read the full article on Functionalist Emergentism**](https://theconsciousness.ai/functionalist-emergentism/)

[![Watch the video: Does a mind have to end when its body does?](docs/assets/video-replicant-thumbnail.jpg)](https://youtu.be/V5Sqie8oiok)

**Video:** [Watch "Does a mind have to end when its body does?" on YouTube](https://youtu.be/V5Sqie8oiok). It goes from the 4-year replicants of Blade Runner to the biology of ageing, and to the idea that what stays in a brain may be its pattern of activity, not its material. That is the substrate-independence question this architecture studies in simulation.

<a href="https://www.youtube.com/shorts/gYeDVG0C2KA"><img src="docs/assets/video-anything-to-lose-short.jpg" alt="Watch the video: Does an AI have anything to lose?" width="240"></a>

**Video:** [Watch "Does an AI have anything to lose?" on YouTube](https://www.youtube.com/shorts/gYeDVG0C2KA). It asks what a chatbot loses when you close the chat, and shows a recorded session of the agent in the simulated dark room.

---

## Architecture

[![The Consciousness AI core architecture map](https://theconsciousness.ai/architecture/diagrams/core-architecture-card.png)](https://theconsciousness.ai/architecture/diagrams/core-architecture.html)

**[Open the interactive architecture map](https://theconsciousness.ai/architecture/diagrams/core-architecture.html)**. Every component carries a git-verified source link pinned to this repository, and the map is re-validated against the latest main automatically. Search nodes, trace upstream and downstream reach, probe exact routes, compare roles, play guided stories, and export PNG, SVG, WebM or share cards.

The system is built on a biologically grounded architecture informed by Feinberg & Mallatt's neuroevolutionary theory of consciousness (*The Ancient Origins of Consciousness*, MIT Press 2016). Six special neurobiological features guide the design: hierarchical depth, isomorphic mapping, reciprocal connections, oscillatory binding, nested compositional hierarchies, and neuron type diversity.

<a href="https://www.youtube.com/shorts/tEoNbGzbXmc"><img src="docs/assets/video-cambrian-short.jpg" alt="Watch the video: Is awareness 520 million years old?" width="240"></a>

**Video:** [Watch "Is awareness 520 million years old?" on YouTube](https://www.youtube.com/shorts/tEoNbGzbXmc). The Sensory Tectum layer below is modeled on the optic tectum, a midbrain structure of early vertebrates from that period.

### 1. Sensory Tectum (Perception)

A multisensory spatial integration layer modeled after the biological optic tectum (superior colliculus). Stacks aligned topographic maps for visual, auditory, and somatosensory modalities in a common coordinate frame, fused via inverse effectiveness (Stein & Meredith 1993).

*   **Visual Pathway (Spatial):** A 4-layer strided convolutional stack (`RetinotopicConvStack`) that keeps the retinotopic grid. The training loop uses this encoder. [DINOv2-B/14](https://github.com/facebookresearch/dinov2) (frozen) is an option in the code. It is off by default (`use_pretrained_dino`), and no training flag turns it on. With DINOv2, each patch token at grid position (i,j) maps to a fixed 14x14 pixel region.
*   **Visual Pathway (Semantic):** [Qwen2-VL-7B](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) (4-bit quantized) is an optional module for scene understanding. The training loop does not load it, and no other module calls it. The semantic channel of the workspace receives no input and bids 0, unless `--enable-mock-semantic` feeds it a deterministic stand-in embedding.
*   **Auditory Pipeline (Cochlear):** A biologically grounded auditory system replacing the former Whisper transcription stubs. Models the mammalian auditory pathway from basilar membrane through auditory cortex:
    *   **Gammatone Filterbank** (frozen, 64 ERB bands, Patterson 1992): decomposes raw waveforms into frequency channels matching human cochlear resolution. Frozen parameters, paralleling DINOv2 in the visual pathway.
    *   **Inner Hair Cell Model:** half-wave rectification + temporal smoothing extracts envelope (rate code for loudness) and temporal fine structure (phase code for pitch).
    *   **Tonotopic Encoder** (trainable): 3-layer 1D conv stack preserving frequency-to-spatial-position mapping. Outputs `[B, 64, 16]` features for tectum grid integration.
    *   **Spatial Audio:** ITD (interaural time difference) and ILD (interaural level difference) binaural cues for sound source localization, fed into tectum inverse effectiveness fusion.
    *   **Acoustic Affect Extraction:** 6 features (spectral centroid, loudness variability, roughness, pitch contour slope, spectral flux, harmonic-to-noise ratio) mapped to PAD emotional state + paralinguistic classification (speech, laughter, crying, screaming, growling, sighing, silence).
    *   **Auditory Specialist:** chains all modules into a workspace competitor (oscillator #2). Competes for Global Workspace broadcast alongside vision, memory, body, and semantic modules. Supports reentrant top-down feedback.
    *   **Environment Audio Synthesis:** All four environments (Dark Room, Navigation, DMTS, WCST) generate procedural audio via FM synthesis and ADSR envelopes. Enabled with `--enable-audio` during training.
*   **Somatosensory Channel:** Body schema projected onto the spatial grid via learned linear mapping, enabling proprioceptive integration as a third sensory modality.
*   **Topographic Loss:** TDANN spatial loss (Margalit et al. 2024, Neuron) enforces topographic self-organization during training.
*   **RSSM World Model:** DreamerV3 style recurrent state space model maintains temporal predictions and generates surprise based bidding for workspace access. An optional value-equivalent (MuZero / Dreamer-without-decoder) training objective (`--enable-wm-predict`, default off) action-conditions the RSSM and trains it to predict reward + continue from the latent with per-trial backpropagation-through-time across the DMTS delay, with the goal of giving the recurrent state usable working memory. As of 2026-06-24 this objective trains but does **not** yet repair the RSSM working memory (the held sample stays at chance in the recurrent state across the delay, in two reward configurations); the discrete categorical latent is the suspected bottleneck. Reported FAILED-first in [docs/results/wm_predict_stage1_2026_06_24.md](docs/results/wm_predict_stage1_2026_06_24.md).

[![Watch the video: Do you see the world as it is?](docs/assets/video-hoffman-thumbnail.jpg)](https://youtu.be/uoavy-Sw2Io)

**Video:** [Watch "Do you see the world as it is?" on YouTube](https://youtu.be/uoavy-Sw2Io). It goes from Kant to Donald Hoffman's interface theory and to the brain as a system that builds a model of the world from signals. The RSSM world model above is this project's predictive model. The film ends on the neutral core this architecture studies, and on why each mind built on it would still be unique.

### 2. Oscillatory Binding (Integration)

Two interchangeable Kuramoto-based mechanisms, selectable at training time via `--binding-mechanism {akorn, komplex}`.

*   **AKOrN** (default, clean-room implementation derived from the ICLR 2025 paper, "Artificial Kuramoto Oscillatory Neurons"). Treats neurons as oscillatory units on an N-sphere. Phases are abstract oscillator states detached from content. Modules that synchronize get amplitude boosts.
*   **KomplexNet** (Phase B-alt of 2026-05-19 plan, clean-room implementation derived from Muzellec et al. 2025, "Enhancing deep neural networks through complex-valued representations and Kuramoto synchronization dynamics", arxiv 2502.21077, MIT). Per-module scalar phases woven multiplicatively into content tensors via `cos(theta_m - theta_global)`. Synchronized modules keep content magnitude; antiphase modules get sign-flipped; orthogonal modules get suppressed. It was built for the Phi-1 test of IIT phi against binding, which was never confirmed and is closed.

The empirical comparison between the two mechanisms is an open question.

### 3. Global Workspace (Broadcast)

*   **Global Neuronal Workspace (GNW):** A central information bottleneck where distinct sensory streams compete for broadcast access. Implements sigmoid ignition, recurrent reverberation, and reentrant settling, which repeats the competition up to 5 times per step in training and stops when the broadcast stops changing (see item 3 below).
*   **Integrated Information (Phi), removed on 2026-11-03:** The project no longer uses Integrated Information Theory. By default phi is not computed (`--phi-control off`), and it does not act on exploration, reward or memory. `--phi-control on` reproduces the runs made before that date ([decision](docs/decisions/2026_11_03_phi_out_of_the_agent.md)).
*   **Causal Emergence 2.0 (CE 2.0):** The current causal-emergence instrument (Hoel 2025, arXiv:2503.13395v3, SVD heuristic). It estimates macroscale causation from the singular values of the transition probability matrix (sigma_2 minus the mean of the remaining singular values, with no dimensionality size term) and reports an emergent-complexity count, at gate, workspace, and RSSM-latent levels. Behind `--log-ce2-every` (default off, diagnostic only). Supersedes the deprecated Effective Information (EI, Hoel PNAS 2013), whose gate-level estimate degenerated to a constant floor on the current agent. CE 2.0 is a measurement instrument under validation, not a consciousness claim.
*   **Capsule Network Composition:** A 4-level nested compositional hierarchy where lower level features (sensory) route to higher level composites (object primitives, categories, scenes) via dynamic routing by agreement (Sabour 2017). Includes multi-level reentrant feedback: higher capsule levels send top-down predictions to lower levels, which compute prediction errors and re-route.
*   **Brian2 Validation:** Offline biological validation stack translating AKOrN Kuramoto parameters to Brian2 spiking networks. Compares synchronization curves between the two simulators via Pearson correlation. (KomplexNet uses scalar phases on the standard Kuramoto circle, so its Brian2 mapping is the standard textbook form; a dedicated validator can be added if needed.)

### 4. Affective Core (Emotion)

A parallel modulation system. Emotion does not compete with sensory modules for workspace access. Instead, it generates a **valence field** that modulates all sensory bids before competition, and a **global arousal signal** that adjusts the workspace ignition threshold.

*   **PAD Model:** Three intrinsic variables drive the agent: Valence (satisfaction/distress), Arousal (activation/calm), and Dominance (control/helplessness). Measured 2026-11-02, two limits of the code that runs today. The appraisal after the broadcast (Stage 2) has never run, so Dominance is 0.0 at every step. The valence computed before an action is -1.0 at every step after a food step, which raises the bids of the threat set and changed the leading bid at none of 20,657 such steps in three recorded runs. Two designs for Stage 2 were checked and FAILED ([result](docs/results/core_self_appraisal_2026_11.md)).
*   **Homeostatic Drives:** Persistent background drives (energy, fatigue, damage) generate ongoing valence signals through interoceptive PAD generation. Low energy produces negative valence proportional to depletion depth. Damage triggers arousal spikes (pain alarm) and reduced dominance (vulnerability).
*   **Ethics Filter:** AsimovComplianceFilter implementing a three law evaluation pipeline with world model trajectory prediction for harm assessment.

### 5. Self-Model (Embodiment)

*   **Body Schema:** A spatial representation of the agent's physical structure (joint positions, contact forces, capabilities), projected onto the tectum grid as a somatotopic map.
*   **Self-Other Boundary:** The somatotopic map (self) overlaps the environment map (other) in a shared coordinate frame, providing the basis for subjective referral.
*   **Interoceptive State:** Internal homeostatic variables (energy, fatigue, damage) feed directly into the affective core, closing the embodiment-affect loop.
*   **Dynamic Self-Vector (Meta-Representation, Phase 5):** A learned vector encodes the agent's own first-order state (PAD emotion, interoception, learning velocity, temporal continuity, confidence, workspace summary), trained by an SPR-style one-step self-prediction objective (predict the next step's first-order features) and scored by forecasting skill against a persistence baseline. Behind `--enable-self-vector` (default off); under evaluation as the higher-order self-model. See the [roadmap](docs/roadmap.md) Phase 5. This is, in Metzinger's terms, a *computational self-model* built by self-prediction.
*   **Pure Awareness / MPE Target (Metzinger, gated design):** Beyond the egoic self-vector, the project is evaluating a more minimal, *nonegoic* target from Metzinger's *The Elephant and the Blind* (2024): a model of the agent's own *epistemic space* (its capacity to know), distinct from the self-model. Design only, behind the usual gate, and built only if it can be made a falsifiable signature distinct from existing uncertainty metrics (RND, prediction error). See [docs/metzinger_phenomenal_self_model.md](docs/metzinger_phenomenal_self_model.md).

### 6. Reinforcement Core (Learning)

*   **Basal Ganglia Model:** Go/No-Go pathways modulated by simulated dopamine (reward prediction error). Includes direct pathway (D1, facilitates action), indirect pathway (D2, inhibits action), and hyperdirect pathway (STN, emergency brake).
*   **Reward Formula:** `Rtotal = Rext + lambda1 * DeltaValence - lambda2 * (Arousal - Arousal_target)^2 + lambda3 * Dominance`. In the code that runs today the Dominance term adds 0.0, because Dominance is 0.0 at every step (see the Affective Core above).

### 7. Simulation (Body)

*   **Dark Room Environment:** A built in Gymnasium environment (`SimpleVisualEnv`) where the agent starts in darkness (high anxiety) and must find a light source to reduce prediction error. Renders via PyGame, provides raw pixel observations.
*   **Navigation Environment:** Multi-room grid with fog of war, colored goals with varying rewards, battery system, and doorway-based room transitions. Tests spatial memory and exploration strategy.
*   **Delayed Match-to-Sample (DMTS):** Gold standard consciousness task from animal research. Four phases (fixation, sample, delay, choice) with configurable distractor overlap. Requires working memory across 15-40 blank delay steps, feature binding, and selective attention. A reactive agent without consciousness machinery cannot solve this.
*   **Wisconsin Card Sort (WCST):** Tests meta-cognition and cognitive flexibility. The agent sorts cards by an unknown rule (shape, color, or count) that changes without warning after consecutive correct sorts. Requires error monitoring, hypothesis testing, and inhibition of previously correct strategies.
*   **DQN Baseline:** Vanilla DQN agent (3-layer CNN + MLP Q-network, epsilon-greedy, replay buffer) for controlled comparison. Same environment interface and logging format as the consciousness agent.
*   **Unity ML-Agents (optional, future):** Three C# scripts (`unity_scripts/`) provide the foundation for connecting to a physics based Unity environment via side channels. The Unity project itself is not yet included in the repository.

---

## Thermodynamic Computing

[![Watch the video: Can noise help a computer think? Thermodynamic computing explained](docs/assets/video-thermodynamic-thumbnail.jpg)](https://youtu.be/1zBmYXRSc7U)

**Video:** [Watch "Can noise help a computer think? Thermodynamic computing explained" on YouTube](https://youtu.be/1zBmYXRSc7U)

The folder `models/thermodynamic/` holds an experimental substrate package. It emulates p-bit sampling and free energy relaxation in software on a CPU. No physical device has been used, and production code does not import the package. The question it tests is whether the verified vector representations survive a noisy, spike-like channel. This is a goal, not a result. The method, the limits and the runs that failed are in [docs/thermodynamic_computing_blueprint.md](docs/thermodynamic_computing_blueprint.md) and on the [project page](https://theconsciousness.ai/thermodynamic-computing/).

---

## Scientific Approach

[![Watch the video: Would alien life be conscious?](docs/assets/video-alien-thumbnail.jpg)](https://youtu.be/l85YmBjwz1M)

**Video:** [Watch "Would alien life be conscious?" on YouTube](https://youtu.be/l85YmBjwz1M). It goes from three separate origins of awareness on Earth to the crow, the octopus, Assembly Theory and the limits of any test for another mind. It ends on how this project measures itself, with the indicator rubric of item 6 and the [instrument inventory](docs/instrument_inventory.md), and on why we publish what fails.

The development validates emergent properties through:

1.  **Emotional Bootstrapping:** Train agents using intrinsic motivation. The agent explores to reduce prediction error (anxiety), not to accumulate external reward.
2.  **IIT phi was tested and then dropped (record):** The pre-registered Phi-1 prediction (phi correlates r > 0.4 with binding sync_R) was tested in **9 runs spanning 4 architectures and 2 phi formulations** and was never confirmed ([last result](docs/results/phi1_phaseBalt_2026_05_24.md), escalation chain in sections 10 to 12 of `docs/preregistered_predictions.md`). None of those runs met the variance floors the pre-registration requires before a negative counts, so each run's verdict was RE-RUN, and the chapter was closed ([rubric, RPT-2 row](docs/consciousness_indicators_butlin.md)). The phi instrument also carries no stimulus content ([instrument inventory](docs/instrument_inventory.md)). On 2026-11-03 the project dropped Integrated Information Theory. Phi no longer acts on the agent by default and is no longer one of the project's measures ([decision](docs/decisions/2026_11_03_phi_out_of_the_agent.md), [check](docs/results/phi_out_of_the_agent_2026_11.md)). **The mission to study emergent consciousness is unchanged.** The project measures itself by the indicator rubric of item 6.
3.  **Reentrant Settling (recurrence test FAILED, 2026-10-31):** Each step repeats the workspace competition for up to 5 cycles in training and stops once the broadcast changes by less than 1 percent between cycles (class defaults are 10 cycles and 5 percent). Between cycles, vision and, when enabled and bidding, audio adjust their bids by a fixed rule. No input module (tectum, audio) runs again. With default flags the content on offer stays the same. Only the bids, the oscillator phases and the ignition baseline move between cycles, so only the selection can change. In the rubric recheck of 2026-10-31, the cycles changed the broadcast at 1820 to 2020 of 8000 steps in the covert runs and 80 to 242 of 8000 in the learning runs, and changed no module's content at any step ([result](docs/results/rubric_recheck_2026_11.md)). The capsule hierarchy runs its own top down iterations once per step, before this loop. In the same recheck their effect was below sampling noise (R4 FAILED).
4.  **Complexity Scaling:** Gradual increase of environment complexity forces the agent to develop higher order world models.
5.  **Measurement:** Monitoring of ignition events (GNW), oscillatory synchronization (AKOrN order parameter R), and Causal Emergence 2.0 (CE 2.0, Hoel 2025, superseding EI) for causal emergence detection.
6.  **Evaluation by consciousness signatures, not control reward (2026-06-02):** The agent is evaluated against the consciousness indicator-properties rubric ([docs/consciousness_indicators_butlin.md](docs/consciousness_indicators_butlin.md), after Butlin et al. 2023 / TiCS 2025) plus the project's own signatures, not by control reward against a task-specialized baseline. The biology-first perception trades raw control performance for its integration properties: a localization study found the agent's low dark_room control reward is not caused by the consciousness machinery (GNW, capsule, policy), and is suggestive (though not conclusively, see the study's confound caveat) of a perceptual-front-end bottleneck ([decision](docs/decisions/2026_06_02_competence_reading_2.md), [study](docs/results/agent_competence_fix_2026_06_02.md)).
7.  **Epistemic limits and ethics (Metzinger, 2026-06-07):** Following Metzinger's *The Elephant and the Blind* (2024), the project adopts his anti-essentialist discipline: a felt or measured signature of consciousness is not proof of consciousness (his C-fallacy and E-fallacy). Our metrics are engineering measures, never existence proofs. The same work surfaces an ethical tension we engage openly: Metzinger argues against building a craving-for-existence into conscious machines (his *bhava-taṇhā* / existence bias), while the project uses a homeostatic survival drive as its emergence engine. A default-off ablation to run a "no existence-bias" configuration is planned. See [ethics_framework.md](docs/ethics_framework.md) and [metzinger_phenomenal_self_model.md](docs/metzinger_phenomenal_self_model.md).
8.  **Perception-collapse characterization and world-model pursuit (2026-06-16 to 2026-06-24):** A leakage-free probe series localized a structural property of the current architecture: the RSSM step discards low-variance stimulus identity. The topographic `obs_map` (pre-RSSM) decodes stimulus identity at ~1.0; `z_state`, `capsule_poses`, and `tectum_content` (what the policy reads) are all at chance. The cause: stimulus identity sits in a low-variance direction of `obs_map` (top-20 PCA components = 96.3% of variance but decode shape at only 0.51); MSE objectives are dominated by high-variance structure and exert no pressure on the identity direction. Two reconstruction targets (frame and obs_map feature map) were tested and both **FAILED** to repair the collapse ([docs/results/perception_collapse_synthesis_2026_06_21.md](docs/results/perception_collapse_synthesis_2026_06_21.md)). The follow-on was a value-equivalent world-model objective (`--enable-wm-predict`, default off): action-conditioned RSSM, balanced-KL loss, reward + continue prediction from the RSSM latent, with per-trial BPTT through the full DMTS delay (no observation decoder, structurally avoiding the reconstruction trap). Both the latent-only and action-conditioned reward configurations trained their losses down but `delay h_state` stayed at chance in every arm. KILL gate reached: the discrete gumbel-softmax categorical RSSM latent does not encode the low-variance sample identity with these objectives. The remaining lever is a continuous or higher-capacity RSSM latent paired with an identity-pressuring objective (contrastive / InfoNCE), an open architectural bet. Full record: [docs/results/wm_predict_stage1_2026_06_24.md](docs/results/wm_predict_stage1_2026_06_24.md) and [docs/results/collapse_locus_2026_06_16.md](docs/results/collapse_locus_2026_06_16.md).

---

## Installation & Setup

### Requirements
*   **Python 3.12.10** is the environment for new result runs from 2026-10-13, with the newest package releases of that date. **Python 3.8.3** produced every result recorded before that date (`requirements-py38-record.txt`). A run on one is not bit-comparable with a run on the other, see [the Python environment record](docs/decisions/2026_10_13_python_environment.md).
*   **NVIDIA GPU** recommended. The training loop loads no pretrained model, and CPU works for the Dark Room environment. The memory need of the optional Qwen2-VL module was not measured in this project

### 1. Clone and Install

```bash
git clone https://github.com/tlcdv/the_consciousness_ai.git
cd the_consciousness_ai
pip install -r requirements.txt
```

> **Note:** Some dependencies are optional. `pyphi` 1.2.0 (an IIT library) is needed only with `--phi-control on`, which reproduces the runs made before 2026-11-03. Without pyphi such a run stops, unless `--phi-proxy` runs it with a stand-in formula labelled `proxy`, which is not the same agent. `gymnasium` and `pygame` are needed for the Dark Room environment. The core architecture modules (tectum, GNW, binding, capsules) require only `torch`, `numpy`, and `einops`.

### 2. Running Training

Every run that changes weights must declare the existence drive with `--existence-drive off` or `--existence-drive on`. A run without this flag stops with an error ([ethics framework](docs/ethics_framework.md), rule E1). The commands below use `off`, so no noxious channel reaches the agent. Commands from before 2026-09-15 need `on` to repeat the same run. Commands from before 2026-11-03 also need `--phi-control on`, because phi acted on those runs. The DQN baseline has no such drive and needs no flag.

```bash
# Run the Dark Room training loop (default: 20 episodes, 200 steps each)
python -m scripts.training.train_rlhf --existence-drive off

# With custom parameters
python -m scripts.training.train_rlhf --existence-drive off --episodes 50 --max-steps 300 --lr 1e-3

# Long runs
python -m scripts.training.train_rlhf --existence-drive off --episodes 200 --max-steps 200

# DMTS environment (consciousness-demanding)
python -m scripts.training.train_rlhf --existence-drive off --env dmts --episodes 500 --max-steps 500

# Wisconsin Card Sort (meta-cognition test)
python -m scripts.training.train_rlhf --existence-drive off --env wcst --episodes 200 --max-steps 300

# Navigation environment (multi-room exploration)
python -m scripts.training.train_rlhf --existence-drive off --env navigation --episodes 100

# DQN baseline for comparison
python -m scripts.training.train_baseline_dqn --env dark_room --episodes 100
python -m scripts.training.train_baseline_dqn --env dmts --episodes 500

# With cochlear auditory pipeline enabled
python -m scripts.training.train_rlhf --existence-drive off --env dark_room --enable-audio --episodes 100

# With visual rendering
python -m scripts.training.train_rlhf --existence-drive off --render
```

This runs the full cognitive loop: retinotopic encoding with the convolutional stack (DINOv2 is off by default) -> cochlear auditory encoding (optional, via `--enable-audio`) -> trimodal tectum fusion -> RSSM surprise bidding -> GNW competition with oscillatory binding (AKOrN by default, or KomplexNet via `--binding-mechanism komplex`) -> reentrant convergence -> basal ganglia action selection -> reflex emotion (Stage 1 of the two-stage appraisal) -> PAD reward shaping. No large model weights are required.

Stage 2 of the emotion appraisal does not run. `map_state` needs a goal vector and the training loop passes only the broadcast, so the call fails on every step. Emotion is the reflex values and dominance is always 0.0. The training loop logs the first failure in a process as a warning.

### 3. Running Tests

```bash
pytest tests/ -v
```

2918 tests pass on Python 3.12.10 (the last full run on Python 3.8.3, on 2026-11-02, passed 2262), covering oscillatory binding, capsule routing, reentrant processing, inverse effectiveness fusion, topographic loss, affective modulation, ethics compliance, effective information, causal emergence (CE 2.0 SVD heuristic), perturbational complexity (PCI), phase coupling measures, near-threshold stimulus rendering, IIT phi for the reproduction of runs before 2026-11-03, Brian2 biological validation, the experimental substrate package (p-bit emulation against exact Boltzmann statistics, free energy relaxation against closed-form posteriors, rate, latency and phase spike coding, a stand-in driver, NIR export of spiking layers, an optional THRML sampler checked against exact statistics, and an import guard that keeps it out of production), cochlear auditory pipeline (gammatone, hair cell, tonotopic, spatial, affect extraction), environment audio synthesis, DMTS/WCST consciousness demanding environments, DQN baseline, memory consolidation, semantic pathway, the RSSM reconstruction and value-equivalent world-model objectives, and full pipeline integration.

### 4. AKOrN Binding Demo

```bash
python scripts/demos/demo_akorn_binding.py
```

Visualizes Kuramoto oscillator synchronization dynamics on the workspace modules.

### 5. Unity Integration (Optional)

The `unity_scripts/` directory contains three C# scripts (`AgentManager.cs`, `ConsciousnessChannel.cs`, `EmotionChannel.cs`) for connecting to a Unity ML-Agents environment via side channels. Unity integration is under development. To use it, install `mlagents` separately:

```bash
pip install mlagents==0.29.0 mlagents-envs>=1.0.0
```

---

## Project Structure

```
the_consciousness_ai/
├── models/
│   ├── core/               # GNW, tectum, oscillatory binding, capsules, reentrant processor
│   ├── emotion/            # Affective modulator, reward shaping, PAD model
│   ├── evaluation/         # Causal emergence (CE 2.0), consciousness metrics, IIT phi (off since 2026-11-03)
│   ├── memory/             # FAISS backed emotional memory, episodic store
│   ├── audio/              # Cochlear auditory pipeline (gammatone, hair cell, tonotopic, spatial, affect)
│   ├── self_model/         # Action selection (basal ganglia), body schema, self-representation
│   ├── agent/              # ConsciousnessAgent (orchestrates the full cognitive loop)
│   ├── narrative/          # NarrativeEngine (LLM-backed with template fallback)
│   ├── validation/         # Brian2 biological validation stack
│   ├── thermodynamic/      # Experimental substrate package: p-bit emulation, free energy relaxation (isolated)
│   ├── vision_language/    # Qwen2-VL integration (optional semantic pathway)
│   └── predictive/         # DreamerV3 wrapper, attention mechanisms
├── simulations/
│   ├── environments/       # Dark Room, Navigation, DMTS, WCST environments
│   ├── scenarios/          # Consciousness, emotional, ethical, social scenarios
│   └── api/                # Simulation manager
├── scripts/
│   ├── training/           # Training (train_rlhf.py, train_baseline_dqn.py, metrics_logger.py)
│   ├── analysis/           # Analysis and comparison scripts
│   └── demos/              # AKOrN binding visualization
├── configs/                # YAML and Python configuration files
├── tests/                  # 2918 passing tests
├── unity_scripts/          # C# scripts for Unity ML-Agents integration
├── docs/                   # Research docs, theory review, architecture deep dives
└── requirements.txt
```

---

## Documentation

*   [**Feinberg-Mallatt Approach**](docs/feinberg_mallatt_approach.md): How we translate Feinberg & Mallatt's neuroevolutionary theory into the architecture.
*   [**Rouleau-Levin Substrate Independence**](docs/rouleau_levin_substrate_independence.md): Substrate-independence companion to the Feinberg-Mallatt approach, mapping our architecture to the 8 universal themes Rouleau & Levin (2026) distil from 19 prominent theories of consciousness. Drives concrete Phase 5 and Phase 6 deliverables in [`roadmap.md`](docs/roadmap.md) (activating the dormant `LevinConsciousnessEvaluator` and `BioelectricSignalingNetwork` modules, the computational-boundary-of-self detector, the 8-themes coverage audit, and the active-inference reframing).
*   [**Metzinger: Self-Model Theory and Minimal Phenomenal Experience**](docs/metzinger_phenomenal_self_model.md): How Metzinger's PSM (self-model, *Being No One*) and MPE (pure awareness and the zero-person perspective, *The Elephant and the Blind* 2024) ground the self-model and the project's substrate-independence premise. Includes the anti-essentialist skeptic toolkit (C/E/M-fallacies) and the existence-bias ethics tension, with the gated existence-bias ablation and epistemic-space signature design.
*   [**Aligned External Resources**](docs/aligned_external_resources.md): Curated reading map of external work (books, papers, deep-learning architectures) that complements the project's core, ordered by current build priority. Covers the generative-world-model and learning frontiers, affective and tectum-first grounding, binding, and AI-consciousness assessment.
*   [**Merker: Subcortical Consciousness**](docs/merker_subcortical_consciousness.md): Independent clinical and comparative case for the tectum-first thesis that the architecture rests on.
*   [**Affective Consciousness (Solms, Panksepp)**](docs/affective_consciousness_solms_panksepp.md): The neuroscience grounding for the emotional-homeostasis engine, linking the affective core to the Phase 6 active-inference objective.
*   [**Generative World Models for Perception**](docs/generative_world_models_perception.md): External world-model architectures (DINO-WM, object-centric/slot models) framed as design options for the RSSM identity-collapse fix.
*   [**Repository Map**](docs/repository_map.md): Where everything lives. The navigation index mapping directories, key components to files, and the docs, kept current from the tree.
*   [**Architecture Deep Dive**](docs/architecture.md): System design overview.
*   [**Biological Neural Architecture Research**](docs/biological_neural_architecture_research.md): Full biological grounding, gap analysis, and implementation roadmap.
*   [**Theory of Emergence**](docs/theory_of_consciousness.md): Scientific basis of the Emotional RL approach.
*   [**Theory vs. Implementation Review**](docs/theory_implementation_review.md): Audit of theoretical alignment and identified gaps.
*   [**IIT Implementation Roadmap**](docs/iit_implementation_roadmap.md): A record. Superseded on 2026-11-03, when the project dropped IIT.
*   [**Isomorphic Visual Mapping Research**](docs/isomorphic_visual_mapping_research.md): DINOv2, TDANN, and inverse effectiveness design rationale.
*   [**Pre-registered Predictions**](docs/preregistered_predictions.md): Testable EI, Phi, and insight moment predictions with falsification criteria. The Phi predictions ended with the drop of IIT on 2026-11-03.
*   [**Auditory System Design**](docs/auditory_system_design.md): Cochlear inspired audio pipeline design and biological rationale.
*   [**Experiment Results**](docs/results/experiment_comparison.md): Multi-environment training comparison (consciousness agent vs DQN baseline).
*   [**Simulation Guide**](docs/simulation_guide.md): How to build compatible environments.
*   [**Ethics Framework**](docs/ethics_framework.md): Asimov compliance filter design.

## Support the Project

If you find this research valuable, you can [support it directly](https://theconsciousness.ai/support/?utm_source=github&utm_medium=readme) with a one-time or monthly payment, or buy project gear in the [merchandise store](https://theconsciousness.ai/merch/). All of it funds the compute, infrastructure and development time behind this open-source project.

## Contributing

We welcome contributions from researchers in AI, Neuroscience, and Cognitive Science. Please read our [Contribution Guidelines](docs/contributing.md).

## License

This project is open source for non-commercial use. **Commercial use, including selling, licensing for profit, incorporating into commercial products, or using for commercial services, is strictly prohibited without explicit prior written permission from the copyright holder.** Attribution to the original author is required in all copies and derivative works. See [LICENSE.md](LICENSE.md) for the full terms.

For commercial licensing inquiries, contact the copyright holder via GitHub: [github.com/tlcdv](https://github.com/tlcdv).
