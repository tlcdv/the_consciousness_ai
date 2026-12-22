# Architecture of The Consciousness AI

## System Overview

The system architecture fosters emergent consciousness through orchestrated specialized components. Awareness is not programmed directly. Instead, the system creates conditions where awareness emerges as the optimal strategy for maintaining Emotional Homeostasis in a complex environment.

### Core Architectural Pillars

1.  **Perception (The Senses):**
    *   **Vision (Spatial):** A 4-layer strided convolutional stack that keeps the retinotopic grid for the Sensory Tectum spatial pathway. The training loop uses this encoder. DINOv2-B/14 (frozen) is an option in the code that is off by default, and no training flag turns it on.
    *   **Vision (Semantic):** The SemanticPathway is the 5th workspace competitor. The training loop gives it no input, so it bids 0, unless `--enable-mock-semantic` feeds it a stand-in embedding. Qwen2-VL-7B (4-bit quantized) is an optional module that the training loop does not load.
    *   **Audio:** Cochlear inspired auditory pipeline. Gammatone filterbank (64 ERB bands, frozen) decomposes waveforms into frequency channels, inner hair cell model extracts envelope and temporal fine structure, tonotopic encoder (trainable) produces spatial features for tectum integration, acoustic affect extraction maps 6 spectral features to PAD emotional state.
    *   **Somatosensory:** Body schema projected onto the tectum spatial grid via learned linear mapping for proprioceptive integration.
    *   **Fusion:** Trimodal inverse effectiveness fusion in the TopographicMap (Stein & Meredith 1993). TDANN topographic loss (Margalit 2024) enforces spatial self-organization.

2.  **Reinforcement and Emotion (The Drives):**
    *   **Emotional Homeostasis:** The agent maintains internal state variables: Valence (Satisfaction), Arousal (Anxiety), and Dominance (Control).
    *   **Affective Modulator:** Emotion does not compete for workspace access. Instead, it modulates bids via a valence field and adjusts the GNW ignition threshold via arousal coupling. Interoceptive drives (energy, fatigue, damage) generate additional PAD signals.
    *   **Emotional Reward Shaping:** `Rtotal = Rext + lambda1*DeltaValence - lambda2*(Arousal - Arousal_target)^2 + lambda3*Dominance`. Homeostatic arousal term penalizes deviation from optimal arousal, not arousal itself.

3.  **Consciousness (The Workspace):**
    *   **Global Workspace (GNW):** A central information bottleneck. Specialist modules (vision, audio, memory, body, semantic) compete for broadcast access via sigmoid ignition.
    *   **Oscillatory Binding (AKOrN):** Kuramoto oscillators synchronize module representations. Modules that process related information phase-lock into unified percepts.
    *   **Capsule Composition:** 4-level nested hierarchy (Sabour 2017) between tectum and workspace. Multi-level reentrant feedback: higher levels send predictions down, lower levels send errors up.
    *   **Reentrant Settling:** Each step repeats the workspace competition for up to 5 cycles in training and stops once the broadcast changes by less than 1 percent between cycles (class defaults are 10 cycles and 5 percent). Between cycles, vision and, when enabled and bidding, audio adjust their bids by a fixed rule. No input module (tectum, audio) runs again. With default flags the content on offer stays the same. Only the bids, the oscillator phases and the ignition baseline move between cycles, so only the selection can change. In the rubric recheck of 2026-10-31, the cycles changed the broadcast at 1820 to 2020 of 8000 steps in the covert runs and 80 to 242 of 8000 in the learning runs, and changed no module's content at any step ([result](results/rubric_recheck_2026_11.md)).
    *   **Integrated Information (Phi), removed on 2026-11-03:** The project no longer uses Integrated Information Theory. Phi is not computed by default, and `--phi-control on` reproduces earlier runs ([decision](decisions/2026_11_03_phi_out_of_the_agent.md)).
    *   **Causal Emergence 2.0 (CE 2.0):** The current causal-emergence instrument (Hoel 2025, SVD heuristic on the transition probability matrix), superseding the deprecated Effective Information (EI, Hoel PNAS 2013). Reported at gate, workspace, and RSSM-latent levels behind `--log-ce2-every` (default off). Diagnostic only, under validation.

4.  **Simulation (The Body):**
    *   **Dark Room:** Built in Gymnasium environment. The agent starts in darkness and must find a light source to reduce prediction error.
    *   **Navigation:** Multi-room grid with fog of war, colored goals with varying rewards, battery system.
    *   **DMTS (Delayed Match-to-Sample):** Gold standard consciousness task. Requires working memory across a blank delay period, feature binding, and selective attention.
    *   **WCST (Wisconsin Card Sort):** Tests meta-cognition, cognitive flexibility, and hypothesis testing. Hidden rule changes without warning.
    *   **DQN Baseline:** Vanilla DQN for controlled comparison on the same environments.

---

## The Loop of Emergence

Consciousness emerges from the interaction of these feedback loops:

1.  **Perception-Emotion Loop:** Sensory input drives reflex emotion (surprise, reward delta). Arousal and valence modulate workspace ignition threshold and bid values.

2.  **Emotion-Memory Loop:** High attention/consciousness gates memory storage. Retrieved memories compete for workspace access alongside sensory modules.

3.  **Workspace Competition Loop:** Modules submit bids, AKOrN binding synchronizes related representations, sigmoid ignition selects winners, broadcast content reaches all modules.

4.  **Reentrant Loop:** Broadcast feeds back to specialists (top-down prediction). Vision and, when enabled and bidding, audio adjust their bids, and the competition runs again, up to 5 cycles in training (class default 10), until the broadcast stops changing. No input module recomputes its content.

5.  **Consciousness-Action Loop:** Until 2026-11-03, phi-weighted exploration scaled noise inversely with integration level (high phi = exploit, low phi = explore). Since then phi does not act on the agent by default ([decision](decisions/2026_11_03_phi_out_of_the_agent.md)). The record of that earlier mechanism follows. As of 2026-05-17 the phi signal (both pyphi and RIIU pathways) is too small in absolute scale to drive measurable exploration changes; phi mean sits near 1e-4 to 3e-4. Gate reconstruction loss trains gate networks to predict broadcast dynamics. See `docs/preregistered_predictions.md` sections 7-8 for the empirical state of Phi-driven behavior.

6.  **Action and Outcome:** Basal ganglia model (Go/No-Go pathways) selects actions. Emotional reward shaping reinforces behaviors that maintain homeostasis.

---

## Component Structure

> For the complete, current index of every module and where it lives, see
> [repository_map.md](repository_map.md). The list below is a curated subset of the most
> important files, grouped by concept.

### 1. `models/core/`
*   **`global_workspace.py`**: Central workspace. Runs competition, AKOrN binding, sigmoid ignition, and reverberation.
*   **`sensory_tectum.py`**: Topographic spatial maps with DreamerV3 RSSM, trimodal inverse effectiveness fusion, capsule composition.
*   **`reentrant_processor.py`**: Repeats the GNW competition up to 5 cycles per step in training (class default 10), with a fixed bid feedback rule.
*   **`oscillatory_binding.py`**: AKOrN Kuramoto oscillatory neurons (ICLR 2025).
*   **`capsule_composition.py`**: 4-level hierarchical capsule routing with multi-level reentrant feedback.
*   **`retinotopic_encoder.py`**: Convolutional stack (the encoder the training loop uses) and an optional DINOv2-B/14 frozen backbone, off by default.
*   **`semantic_pathway.py`**: Projection of a 1536-D semantic embedding into the workspace as the 5th competitor. Designed for Qwen2-VL embeddings. The training loop feeds it nothing, or a stand-in with `--enable-mock-semantic`.
*   **`consciousness_core.py`**: Orchestrates the full system. AsimovComplianceFilter ethics.
*   **`consciousness_gating.py`**: 5-node gate subsystem (attention, stability, adaptation, coherence, confidence). Broadcast predictor for reconstruction loss.

### 2. `models/emotion/`
*   **`affective_modulator.py`**: Parallel modulator. Valence field, arousal-threshold coupling, interoceptive PAD generation.
*   **`reward_shaping.py`**: Homeostatic reward formula with PAD terms.
*   **`emotional_processing.py`**: PAD emotional processing core with EMA smoothing.

### 3. `models/evaluation/`
*   **`iit_phi.py`**: IIT Phi from causal gate states, used only with `--phi-control on` since 2026-11-03, to reproduce earlier runs.
*   **`causal_emergence_svd.py`**: Causal Emergence 2.0 (Hoel 2025), the current causal-emergence instrument, superseding EI.
*   **`effective_information.py`**: Hoel's EI framework for causal emergence (deprecated 2026-07; retained for continuity).
*   **`consciousness_monitor.py`**: Metric-only consciousness evaluation (no circular progress factor).

### 4. `models/audio/`
*   **`gammatone_filterbank.py`**: 64 ERB-scale gammatone filters (frozen).
*   **`hair_cell_model.py`**: Half-wave rectification + temporal smoothing.
*   **`tonotopic_encoder.py`**: Trainable 1D conv stack preserving frequency-to-position mapping.
*   **`auditory_specialist.py`**: Chains all audio modules into a workspace competitor.
*   **`spatial_audio.py`**: ITD/ILD binaural localization.
*   **`audio_affect_extractor.py`**: 6 features to PAD + paralinguistic classification.

### 5. `models/self_model/`
*   **`action_selection_core.py`**: Basal ganglia Go/No-Go pathways with dopamine modulation.
*   **`self_representation_core.py`**: Body schema, interoceptive state, capability model.

### 6. `models/memory/`
*   **`memory_core.py`**: Experience storage and retrieval with emotional context.
*   **`emotional_memory_core.py`**: FAISS-backed emotional memory index.

### 7. `scripts/training/`
*   **`train_rlhf.py`**: Full cognitive loop training. Exercises all components.
*   **`train_baseline_dqn.py`**: Vanilla DQN for controlled comparison.
*   **`metrics_logger.py`**: TensorBoard + CSV logging with EI and CE 2.0 computation and insight detection.

---

## Scientific Validation

We validate emergence by observing specific dynamics:

1.  **Anticipatory Behavior:** Does the agent act to prevent future anxiety, implying a mental model of time?
2.  **Insight:** Do insight moments correlate with the agent solving novel problems? (The earlier form of this question used phi spikes. The project dropped phi on 2026-11-03.)
3.  **Homeostasis:** Does the agent autonomously maintain a stable internal emotional state without explicit hard-coded rules?
4.  **Causal Emergence:** Does the workspace carry causal structure the parts do not? Measured with Causal Emergence 2.0 (CE 2.0, Hoel 2025), superseding the deprecated EI comparison, whose gate-level estimate degenerated to a constant floor.
5.  **Binding Necessity:** Does disrupting oscillatory synchronization degrade performance on consciousness-demanding tasks (DMTS, WCST)?
