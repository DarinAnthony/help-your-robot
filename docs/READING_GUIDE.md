# Reading guide: related work for *When Should a Robot Ask for Help?*

Updated 2026-12-05. A map of the related work, with one paragraph per paper on what it does and how it relates to our project. Every arXiv entry was checked against arXiv's own metadata (title, authors, year) on Dec 5; venues are given only where we are sure of them. The PDFs are in `flight/papers/` on Darin's machine (not in git, since we don't redistribute papers); every entry has its arXiv link.

**Stars:** ★★★ read in full, ★★ skim the abstract, figures and conclusion, ★ know it exists and cite it if needed.

## The short version

- **Most 'robot asks for help' work is about ambiguity, not capability.** KnowNo and its successors ask when the *instruction* is unclear, and assume the chosen action will work. Our problem is the reverse: the instruction is clear, but the robot may not be able to do it.
- **The robot-specific problem is predicting outcomes.** A large, recent literature estimates whether a policy will succeed or is failing: calibrated success confidence for VLAs, failure detectors trained only on successes, probes on the policy's internal features, and VLM judges (which are unreliable on contact-rich tasks). Our success predictor V_k is a small instance of this.
- **Almost everyone then thresholds that estimate.** ThriftyDAgger, VLAConf's hand-off, SAFE, KnowNo and the LLM abstention work all decide with a threshold or a budget, which is our baseline B6. Sequential, cost-aware help policies are rarer: classic POMDPs (Rosenthal & Veloso; Chung et al.; trust POMDPs) and a few recent learned ones (Jiang et al. 2026 with offline RL; Banerjee et al. 2026 with a human-cost model).
- **Where we fit.** We compare a threshold on a calibrated success predictor against a belief over hidden difficulty, on the same data, with exact offline scoring. Our finding, that the belief helps mainly by choosing *how* to retry rather than *when* to give up, and that full planning ties QMDP, is a useful data point for this literature.
- **General AI has the same open problem.** LLMs are decently calibrated on what they know (Kadavath et al.), but agents still ask for help badly (HiL-Bench). The tools carry over: calibration, conformal sets, learning to defer.

## Flight reading order (about 6 hours)

| # | Paper | Time | Why read it |
|---|---|---|---|
| 1 | Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners (Ren et al., 2023) | 40 min | The best-known 'robot asks for help' paper. It handles *ambiguity in the instruction* and assumes the chosen action always executes; our problem is the other half: the instruction is clear but the robot may not be able to do it. |
| 2 | Modeling Humans as Observation Providers using POMDPs (Rosenthal & Veloso, 2011) | 25 min | Classic POMDP formulation with an explicit ask action. Also a known caveat: QMDP-style approximations undervalue pure information gathering. |
| 3 | When to Ask for Help: Introspection in Multi-Robot Teams (Chung et al., 2017) | 15 min | The closest structural precedent for our hidden *difficulty* state: a belief over capability drives the ask decision. |
| 4 | Learning When a Robot Should Ask For Help: Adaptive Intervention Requests in Human-Robot Teaming (Jiang et al., 2026) | 35 min | The closest recent system to ours: a learned, sequential help policy trained offline. Compare to our B9 (fitted Q) and to the belief planner. |
| 5 | A Human-in-the-Loop Confidence-Aware Failure Recovery Framework for Modular Robot Policies (Banerjee et al., 2026) | 30 min | Explicitly cost-sensitive help-seeking with calibrated uncertainty, like ours; it chooses *what* to ask about, while we choose *how* to retry. |
| 6 | When Should a Failing Robot Ask? Initiating Corrective Human-Robot Dialogue from Audited Sensor Evidence (Pathak & Krishna, 2026) | 30 min | Directly about 'when should a failing robot ask', with injected faults like ours. Supports our use of explicit outcome types (unreachable, grasp miss…) rather than VLM judgments. |
| 7 | ThriftyDAgger: Budget-Aware Novelty and Risk Gating for Interactive Imitation Learning (Hoque et al., 2021) | 30 min | The standard robot-gated help trigger: a threshold on a learned risk estimate, i.e. our B6 idea in an imitation-learning loop. |
| 8 | VLAConf: Calibrated Task-Success Confidence for Vision-Language-Action Models (Huang et al., 2026) | 35 min | The modern version of our success predictor V_k, on the same policy family we fine-tuned. Its help hand-off is a threshold rule, i.e. our B6. |
| 9 | SAFE: Multitask Failure Detection for Vision-Language-Action Models (Gu et al., 2025) | 30 min | Shows outcome uncertainty can be read from the policy's own features; a candidate observation model for a learned-policy version of our planner. |
| 10 | Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies (Xu et al., 2025) | 35 min | Answers 'how do you get a failure signal without failure data?', the bottleneck we hit with the pi0.5 shelf policy (5 successes in 30). |
| 11 | Language Models (Mostly) Know What They Know (Kadavath et al., 2022) | 30 min | The LLM analogue of our success predictor V_0: predicting your own success before trying. |
| 12 | HiL-Bench (Human-in-Loop Benchmark): Do Agents Know When to Ask for Help? (Trinh et al., 2026) | 25 min | Shows 'knowing when to ask' is still unsolved for general AI agents, which makes the robot version timely. |

Our own background report, [`uncertainty-methods-report.md`](../uncertainty-methods-report.md) (Nov 13), checks the headline numbers of several of these papers and is worth reading alongside.

## Robots that ask for help

Systems that decide when a robot should ask a person. Most handle *ambiguity* (which plan did the user mean?); a few handle *capability* (can I do this?), which is our problem.

**★★★ Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners**  
Ren, A. Z., et al. (2023). *Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners*. CoRL 2023. arXiv:2307.01928. [link](https://arxiv.org/abs/2307.01928) · PDF: `flight/papers/1_robots_asking_for_help/01_KnowNo_2307.01928.pdf`

- *What it does:* LLM planner proposes options as a multiple-choice question; conformal prediction turns the option scores into a set, and the robot asks whenever the set holds more than one option. Gives a coverage guarantee on task success.
- *For us:* The best-known 'robot asks for help' paper. It handles *ambiguity in the instruction* and assumes the chosen action always executes; our problem is the other half: the instruction is clear but the robot may not be able to do it.

**★★ Introspective Planning: Aligning Robots' Uncertainty with Inherent Task Ambiguity**  
Liang, K., et al. (2024). *Introspective Planning: Aligning Robots' Uncertainty with Inherent Task Ambiguity*. NeurIPS 2024. arXiv:2402.06529. [link](https://arxiv.org/abs/2402.06529) · PDF: `flight/papers/1_robots_asking_for_help/02_IntrospectivePlanning_2402.06529.pdf`

- *What it does:* Adds LLM-generated rationales retrieved from a knowledge base before the conformal step, which tightens the sets and cuts unnecessary questions relative to KnowNo.
- *For us:* Shows the KnowNo line keeps improving the *calibration* of a one-shot ask decision; none of it reasons over several attempts.

**★ LBAP: Improved Uncertainty Alignment of LLM Planners using Bayesian Inference**  
Mullen, J. F. and Manocha, D. (2024). *LBAP: Improved Uncertainty Alignment of LLM Planners using Bayesian Inference*. arXiv:2403.13198. [link](https://arxiv.org/abs/2403.13198) · PDF: `flight/papers/1_robots_asking_for_help/03_LBAP_2403.13198.pdf`

- *What it does:* Calibrates LLM-planner confidence with Bayesian inference that combines scene grounding and world knowledge; fewer help requests at the same success rate. (Earlier arXiv versions called it LAP.)
- *For us:* Another one-shot calibrated-confidence trigger; a threshold policy in our taxonomy.

**★ CoFineLLM: Conformal Finetuning of LLMs for Language-Instructed Robot Planning**  
Wang, J., et al. (2025). *CoFineLLM: Conformal Finetuning of LLMs for Language-Instructed Robot Planning*. arXiv:2511.06575. [link](https://arxiv.org/abs/2511.06575) · PDF: `flight/papers/1_robots_asking_for_help/04_CoFineLLM_2511.06575.pdf`

- *What it does:* Fine-tunes the LLM planner with a loss that is aware of conformal prediction sets, so the sets (and help requests) shrink at the same coverage.
- *For us:* Cite only as part of the KnowNo family.

**★★ Grounding Multimodal LLMs to Embodied Agents that Ask for Help with Reinforcement Learning**  
Ramrakhya, R., et al. (2025). *Grounding Multimodal LLMs to Embodied Agents that Ask for Help with Reinforcement Learning*. arXiv:2504.00907. [link](https://arxiv.org/abs/2504.00907) · PDF: `flight/papers/1_robots_asking_for_help/05_AskToAct_2504.00907.pdf`

- *What it does:* Trains a multimodal LLM agent with online RL to ask clarifying questions in embodied rearrangement tasks ('Ask-to-Act').
- *For us:* The learned-policy precedent for asking: RL decides when to ask, like our B9, but for ambiguity rather than capability.

**★★★ Learning When a Robot Should Ask For Help: Adaptive Intervention Requests in Human-Robot Teaming**  
Jiang, Y., et al. (2026). *Learning When a Robot Should Ask For Help: Adaptive Intervention Requests in Human-Robot Teaming*. arXiv:2611.31925. [link](https://arxiv.org/abs/2611.31925) · PDF: `flight/papers/1_robots_asking_for_help/06_Jiang_WhenRobotShouldAsk_2611.31925.pdf`

- *What it does:* Learns when a navigating robot should request a human intervention, with offline RL trained on past interventions' helpfulness and the robot's progress; deployed on a legged robot.
- *For us:* The closest recent system to ours: a learned, sequential help policy trained offline. Compare to our B9 (fitted Q) and to the belief planner.

**★★ When To Seek Help: Trust-Aware Assistance Seeking in Human-Supervised Autonomy**  
Mangalindan, D. H., et al. (2024). *When To Seek Help: Trust-Aware Assistance Seeking in Human-Supervised Autonomy*. arXiv:2410.20496. [link](https://arxiv.org/abs/2410.20496) · PDF: `flight/papers/1_robots_asking_for_help/07_TrustAwareAssistanceSeeking_2410.20496.pdf`

- *What it does:* POMDP in which the hidden state is the supervisor's *trust*; the robot chooses between attempting and asking, and the optimal policy is a threshold on the belief about trust.
- *For us:* Same action structure as ours (attempt vs. ask with a hidden state), but the hidden variable is the human, not the task difficulty.

**★★★ A Human-in-the-Loop Confidence-Aware Failure Recovery Framework for Modular Robot Policies**  
Banerjee, R., et al. (2026). *A Human-in-the-Loop Confidence-Aware Failure Recovery Framework for Modular Robot Policies*. HRI 2026. arXiv:2602.10289. [link](https://arxiv.org/abs/2602.10289) · PDF: `flight/papers/1_robots_asking_for_help/08_Banerjee_ConfidenceAwareRecovery_2602.10289.pdf`

- *What it does:* For a modular robot policy (perception, planning, control), estimates which module is failing with calibrated uncertainty and decides whether to query the human using a model of the human's cost. Robot-assisted feeding.
- *For us:* Explicitly cost-sensitive help-seeking with calibrated uncertainty, like ours; it chooses *what* to ask about, while we choose *how* to retry.

**★★★ When Should a Failing Robot Ask? Initiating Corrective Human-Robot Dialogue from Audited Sensor Evidence**  
Pathak, E. and Krishna, L. (2026). *When Should a Failing Robot Ask? Initiating Corrective Human-Robot Dialogue from Audited Sensor Evidence*. arXiv:2609.21942. [link](https://arxiv.org/abs/2609.21942) · PDF: `flight/papers/1_robots_asking_for_help/09_WhenShouldFailingRobotAsk_2609.21942.pdf`

- *What it does:* After a failure, should the robot trust its own diagnosis, consult another sensor, or ask a person? A benchmark with injected failure causes shows some causes are visible only in force data, and VLMs' decisions to refuse track the prompt layout rather than the evidence.
- *For us:* Directly about 'when should a failing robot ask', with injected faults like ours. Supports our use of explicit outcome types (unreachable, grasp miss…) rather than VLM judgments.

**★ Explore until Confident: Efficient Exploration for Embodied Question Answering**  
Ren, A. Z., et al. (2024). *Explore until Confident: Efficient Exploration for Embodied Question Answering*. RSS 2024. arXiv:2403.15941. [link](https://arxiv.org/abs/2403.15941) · PDF: `flight/papers/1_robots_asking_for_help/10_ExploreUntilConfident_2403.15941.pdf`

- *What it does:* An embodied question-answering agent explores until a calibrated (conformal) VLM answer set is small enough to stop.
- *For us:* Stopping rule from calibrated uncertainty; the 'explore vs. commit' cousin of 'try vs. ask'.

**★ Asking Before Acting: Gather Information in Embodied Decision Making with Language Models**  
Chen, X., et al. (2023). *Asking Before Acting: Gather Information in Embodied Decision Making with Language Models*. arXiv:2305.15695. [link](https://arxiv.org/abs/2305.15695) · PDF: `flight/papers/1_robots_asking_for_help/11_AskingBeforeActing_2305.15695.pdf`

- *What it does:* An embodied LLM agent learns to ask the human questions to gather missing information before acting.
- *For us:* Information-gathering by asking; related to our deferred INSPECT action.

**★ Vision-based Navigation with Language-based Assistance via Imitation Learning with Indirect Intervention**  
Nguyen, K., et al. (2018). *Vision-based Navigation with Language-based Assistance via Imitation Learning with Indirect Intervention*. CVPR 2019. arXiv:1812.04155. [link](https://arxiv.org/abs/1812.04155) · PDF: `flight/papers/1_robots_asking_for_help/12_VNLA_1812.04155.pdf`

- *What it does:* Navigation agent that can request help from an assistant giving language subgoals, trained with imitation learning.
- *For us:* Early learned help-requesting in embodied navigation.

**★ Help, Anna! Visual Navigation with Natural Multimodal Assistance via Retrospective Curiosity-Encouraging Imitation Learning**  
Nguyen, K. and Daumé, H. (2019). *Help, Anna! Visual Navigation with Natural Multimodal Assistance via Retrospective Curiosity-Encouraging Imitation Learning*. EMNLP 2019. arXiv:1909.01871. [link](https://arxiv.org/abs/1909.01871) · PDF: `flight/papers/1_robots_asking_for_help/13_HelpAnna_1909.01871.pdf`

- *What it does:* 'Help, Anna!': a navigation agent asks for natural multimodal assistance and is trained to make use of it.
- *For us:* Same line as VNLA.

**★★ A Framework for Learning to Request Rich and Contextually Useful Information from Humans**  
Nguyen, K., et al. (2021). *A Framework for Learning to Request Rich and Contextually Useful Information from Humans*. arXiv:2110.08258. [link](https://arxiv.org/abs/2110.08258) · PDF: `flight/papers/1_robots_asking_for_help/14_Nguyen_LearningToRequestInfo_2110.08258.pdf`

- *What it does:* Hierarchical RL framework for deciding *when* to ask and *what* kind of information to request from an assistant; large gains on unseen navigation environments.
- *For us:* A clean statement of help-seeking as sequential decision-making with a cost for asking.

**★★ Do As I Can, Not As I Say: Grounding Language in Robotic Affordances**  
Ahn, M., et al. (2022). *Do As I Can, Not As I Say: Grounding Language in Robotic Affordances*. CoRL 2022. arXiv:2204.01691. [link](https://arxiv.org/abs/2204.01691) · PDF: `flight/papers/1_robots_asking_for_help/15_SayCan_2204.01691.pdf`

- *What it does:* SayCan: an LLM proposes skills and learned value functions score whether each skill can succeed from the current state; the product picks the next skill.
- *For us:* The standard example of using a learned value function as a feasibility estimate, which is exactly what our V_k and B6 do.

**★★★ Modeling Humans as Observation Providers using POMDPs**  
Rosenthal, S. and Veloso, M. (2011). *Modeling Humans as Observation Providers using POMDPs*. RO-MAN 2011. http://www.rosenthalphd.com/papers/Rosenthal_ROMAN11.pdf [link](http://www.rosenthalphd.com/papers/Rosenthal_ROMAN11.pdf) · PDF: `flight/papers/1_robots_asking_for_help/16_Rosenthal_Veloso_HOP-POMDP.pdf`

- *What it does:* HOP-POMDP: a POMDP where a robot can ask nearby humans, who answer only if available. Shows availability-aware policies differ from naive ones.
- *For us:* Classic POMDP formulation with an explicit ask action. Also a known caveat: QMDP-style approximations undervalue pure information gathering.

**★★ When to Ask for Help: Introspection in Multi-Robot Teams**  
Chung, J. J., Milliken, L., Hollinger, G. A. and Tumer, K. (2017). *When to Ask for Help: Introspection in Multi-Robot Teams*. workshop paper. https://jenjenchung.github.io/anthropomorphic/Papers/Chung2017ask.pdf [link](https://jenjenchung.github.io/anthropomorphic/Papers/Chung2017ask.pdf) · PDF: `flight/papers/1_robots_asking_for_help/17_Chung_WhenToAskCapabilityPOMDP.pdf`

- *What it does:* POMDP with a hidden 'novice/expert' capability state for a multi-robot team, updated from team reward; actions are request or don't request help.
- *For us:* The closest structural precedent for our hidden *difficulty* state: a belief over capability drives the ask decision.

## Predicting outcomes and detecting failures

The robot-specific piece: estimating whether an attempt will succeed or is failing. This is what our success predictor V_k and the planner's observation model do.

**★★★ VLAConf: Calibrated Task-Success Confidence for Vision-Language-Action Models**  
Huang, D., et al. (2026). *VLAConf: Calibrated Task-Success Confidence for Vision-Language-Action Models*. arXiv:2605.29605. [link](https://arxiv.org/abs/2605.29605) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/01_VLAConf_2605.29605.pdf`

- *What it does:* Calibrated task-success confidence for flow-matching VLAs (incl. π0.5): a network trained on successful runs scores how unusual the current state is, and a small calibrator maps that to P(success). Also tests help hand-off triggered by the confidence.
- *For us:* The modern version of our success predictor V_k, on the same policy family we fine-tuned. Its help hand-off is a threshold rule, i.e. our B6.

**★★ Confidence Calibration in Vision-Language-Action Models**  
Zollo, T. P. and Zemel, R. (2025). *Confidence Calibration in Vision-Language-Action Models*. arXiv:2507.17383. [link](https://arxiv.org/abs/2507.17383) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/02_Zollo_VLACalibration_2507.17383.pdf`

- *What it does:* Studies confidence calibration of VLAs; averaging action confidence over rephrased instructions and time improves calibration without training.
- *For us:* Useful if the team wants to calibrate pi0.5 directly instead of training a separate predictor.

**★★★ SAFE: Multitask Failure Detection for Vision-Language-Action Models**  
Gu, Q., et al. (2025). *SAFE: Multitask Failure Detection for Vision-Language-Action Models*. arXiv:2506.09937. [link](https://arxiv.org/abs/2506.09937) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/03_SAFE_2506.09937.pdf`

- *What it does:* SAFE: a failure detector on VLA internal features that generalizes to unseen tasks, with conformal thresholds that trade detection time against accuracy. Tested on OpenVLA, π0 and π0-FAST.
- *For us:* Shows outcome uncertainty can be read from the policy's own features; a candidate observation model for a learned-policy version of our planner.

**★★ Introspective Features for Failure Prediction in Vision-Language-Action Models**  
Shangguan, Z., et al. (2026). *Introspective Features for Failure Prediction in Vision-Language-Action Models*. arXiv:2612.06308. [link](https://arxiv.org/abs/2612.06308) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/04_IntrospectiveFeaturesVLA_2612.06308.pdf`

- *What it does:* Predicts VLA failure from relationships among internal signals (attention, value vectors, hidden states) and how they evolve, earlier than prior detectors.
- *For us:* Latest in the 'read failure from the VLA's internals' line.

**★★★ Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies**  
Xu, C., et al. (2025). *Can We Detect Failures Without Failure Data? Uncertainty-Aware Runtime Failure Detection for Imitation Learning Policies*. RSS 2025. arXiv:2503.08558. [link](https://arxiv.org/abs/2503.08558) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/05_FAIL-Detect_2503.08558.pdf`

- *What it does:* FAIL-Detect: runtime failure detection for imitation-learning policies trained only on successful runs, using OOD scores with time-varying conformal thresholds.
- *For us:* Answers 'how do you get a failure signal without failure data?', the bottleneck we hit with the pi0.5 shelf policy (5 successes in 30).

**★★ Failure Prediction at Runtime for Generative Robot Policies**  
Römer, R., et al. (2025). *Failure Prediction at Runtime for Generative Robot Policies*. NeurIPS 2025. arXiv:2510.09459. [link](https://arxiv.org/abs/2510.09459) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/06_FIPER_2510.09459.pdf`

- *What it does:* FIPER: failure prediction for generative policies from observation novelty (random network distillation) plus action-chunk uncertainty, without failure data.
- *For us:* Same problem as FAIL-Detect, different signals.

**★★ Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress**  
Agia, C., et al. (2024). *Unpacking Failure Modes of Generative Policies: Runtime Monitoring of Consistency and Progress*. CoRL 2024. arXiv:2410.04640. [link](https://arxiv.org/abs/2410.04640) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/07_Sentinel_2410.04640.pdf`

- *What it does:* Sentinel: splits failures into erratic ones (caught by temporal inconsistency of a diffusion policy's samples) and slow task-progress failures (caught by a VLM watching the video).
- *For us:* A useful vocabulary for failure types; also shows raw policy variance is a weak detector.

**★ Shifting Uncertainty to Critical Moments: Towards Reliable Uncertainty Quantification for VLA Model**  
Tang, Y., et al. (2026). *Shifting Uncertainty to Critical Moments: Towards Reliable Uncertainty Quantification for VLA Model*. arXiv:2603.18342. [link](https://arxiv.org/abs/2603.18342) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/08_TokenEntropyVLA_2603.18342.pdf`

- *What it does:* Better aggregation of token-level uncertainty for VLA rollouts: max-pooling over windows and motion-aware weighting instead of a rollout mean.
- *For us:* Evidence that naive entropy is a poor failure signal.

**★★ Failure Prediction with Statistical Guarantees for Vision-Based Robot Control**  
Farid, A., et al. (2022). *Failure Prediction with Statistical Guarantees for Vision-Based Robot Control*. arXiv:2202.05894. [link](https://arxiv.org/abs/2202.05894) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/09_Farid_FailurePredictionGuarantees_2202.05894.pdf`

- *What it does:* Failure predictors for vision-based controllers with PAC-Bayes bounds on false-positive and false-negative rates.
- *For us:* The 'statistical guarantees' option for our success predictor.

**★ Deployment-Time Reliability of Learned Robot Policies**  
Agia, C. (2026). *Deployment-Time Reliability of Learned Robot Policies*. arXiv:2603.11400. [link](https://arxiv.org/abs/2603.11400) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/10_Agia_DeploymentTimeReliability_2603.11400.pdf`

- *What it does:* PhD dissertation on making learned robot policies reliable at deployment: runtime monitoring, data attribution of failures, and estimating the joint success probability of chained behaviors.
- *For us:* A broad survey-like read from the Sentinel author.

**★★ Hindsight Unlocks Robot Test-Time Compute**  
Hong, S., et al. (2026). *Hindsight Unlocks Robot Test-Time Compute*. arXiv:2611.39882. [link](https://arxiv.org/abs/2611.39882) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/11_HindsightTestTimeCompute_2611.39882.pdf`

- *What it does:* Outcomes are much easier to recognize from a recording of the execution than to predict before acting; trains a pre-action verifier from labels produced by an execution 'reader'.
- *For us:* Speaks to the gap we see: V0 is weak before the first try (AUROC 0.75) and much better after a failure is observed.

**★ FPC-VLA: A Vision-Language-Action Framework with a Supervisor for Failure Prediction and Correction**  
Yang, Y., et al. (2025). *FPC-VLA: A Vision-Language-Action Framework with a Supervisor for Failure Prediction and Correction*. arXiv:2509.04018. [link](https://arxiv.org/abs/2509.04018) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/12_FPC-VLA_2509.04018.pdf`

- *What it does:* Adds a VLM supervisor to a VLA that predicts failures at keyframes and issues corrective language instructions.
- *For us:* Failure prediction coupled to *correction*, analogous to our adjust action.

**★★ FailBench: How Reliable are VLMs at Judging Robot Task Success?**  
Navasardyan, Z., et al. (2026). *FailBench: How Reliable are VLMs at Judging Robot Task Success?*. arXiv:2609.03611. [link](https://arxiv.org/abs/2609.03611) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/13_FailBench_2609.03611.pdf`

- *What it does:* FailBench: 2,197 real and simulated manipulation attempts for judging success; the best VLM reaches 0.77 balanced accuracy and is near chance on contact-rich tasks.
- *For us:* A warning against using VLMs as the success sensor in contact-rich tasks.

**★ Vision-Language Models as Success Detectors**  
Du, Y., et al. (2023). *Vision-Language Models as Success Detectors*. arXiv:2303.07280. [link](https://arxiv.org/abs/2303.07280) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/14_VLMsAsSuccessDetectors_2303.07280.pdf`

- *What it does:* Fine-tunes VLMs as success detectors posed as visual question answering, across simulated and real domains.
- *For us:* Early 'VLM as success detector' reference.

**★ AHA: A Vision-Language-Model for Detecting and Reasoning Over Failures in Robotic Manipulation**  
Duan, J., et al. (2024). *AHA: A Vision-Language-Model for Detecting and Reasoning Over Failures in Robotic Manipulation*. ICLR 2025. arXiv:2410.00371. [link](https://arxiv.org/abs/2410.00371) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/15_AHA_2410.00371.pdf`

- *What it does:* AHA: an open VLM fine-tuned to detect and explain manipulation failures; its feedback improves downstream planning.
- *For us:* Failure *explanation*, not calibrated probability.

**★ Guardian: Detecting Robotic Manipulation Failures with Vision-Language Models**  
Pacaud, P., et al. (2025). *Guardian: Detecting Robotic Manipulation Failures with Vision-Language Models*. arXiv:2512.01946. [link](https://arxiv.org/abs/2512.01946) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/16_Guardian_2512.01946.pdf`

- *What it does:* Guardian: VLM that checks plans and each subtask for failures, trained on a large automatically generated failure dataset.
- *For us:* Same family as AHA.

**★ REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction**  
Liu, Z., et al. (2023). *REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction*. CoRL 2023. arXiv:2306.15724. [link](https://arxiv.org/abs/2306.15724) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/17_REFLECT_2306.15724.pdf`

- *What it does:* REFLECT: summarizes multisensory robot experience hierarchically so an LLM can explain failures and plan corrections.
- *For us:* Failure explanation for replanning.

**★★ Vision Language Models are In-Context Value Learners**  
Ma, Y. J., et al. (2024). *Vision Language Models are In-Context Value Learners*. ICLR 2025. arXiv:2411.04549. [link](https://arxiv.org/abs/2411.04549) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/18_GVL_InContextValue_2411.04549.pdf`

- *What it does:* GVL: prompts a VLM to predict task progress for shuffled video frames, giving a value function with no training.
- *For us:* A zero-shot alternative to training V_k.

**★ SeeQ: Training Generalist Value Functions for Long-Horizon Robotic Manipulation**  
Singh, S., et al. (2026). *SeeQ: Training Generalist Value Functions for Long-Horizon Robotic Manipulation*. arXiv:2609.22085. [link](https://arxiv.org/abs/2609.22085) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/19_SeeQ_2609.22085.pdf`

- *What it does:* SeeQ: learns Q-values for the active subtask from offline robot data to rank candidate actions on long-horizon tasks.
- *For us:* Learned value functions for real manipulation, the scaled-up version of our success predictor.

**★ Learning to Imagine Manipulation Goals for Robot Task Planning**  
Paxton, C., et al. (2017). *Learning to Imagine Manipulation Goals for Robot Task Planning*. arXiv:1711.02783. [link](https://arxiv.org/abs/1711.02783) · PDF: `flight/papers/2_outcome_uncertainty_failure_prediction/20_Paxton_ImagineGoals_1711.02783.pdf`

- *What it does:* Learns a value function and action prior over imagined goal states for task planning; predicts successes much better than failures.
- *For us:* Early example of a learned success estimator for manipulation planning.

## Robot-gated interactive imitation learning

Robots that hand control to a human during learning or deployment when a learned risk or novelty score crosses a threshold.

**★★★ ThriftyDAgger: Budget-Aware Novelty and Risk Gating for Interactive Imitation Learning**  
Hoque, R., et al. (2021). *ThriftyDAgger: Budget-Aware Novelty and Risk Gating for Interactive Imitation Learning*. ICRA 2022. arXiv:2109.08273. [link](https://arxiv.org/abs/2109.08273) · PDF: `flight/papers/3_interactive_imitation_robot_gated/01_ThriftyDAgger_2109.08273.pdf`

- *What it does:* ThriftyDAgger: the robot hands control to a human when the state is novel *or* when a learned Q-function says failure is likely, under a budget of human time.
- *For us:* The standard robot-gated help trigger: a threshold on a learned risk estimate, i.e. our B6 idea in an imitation-learning loop.

**★ Query-Efficient Imitation Learning for End-to-End Autonomous Driving**  
Zhang, J. and Cho, K. (2016). *Query-Efficient Imitation Learning for End-to-End Autonomous Driving*. AAAI 2017. arXiv:1605.06450. [link](https://arxiv.org/abs/1605.06450) · PDF: `flight/papers/3_interactive_imitation_robot_gated/02_SafeDAgger_1605.06450.pdf`

- *What it does:* SafeDAgger: a safety policy predicts whether the learner will deviate from the expert and hands control over if so.
- *For us:* First learned 'should I hand over?' predictor in imitation learning.

**★ EnsembleDAgger: A Bayesian Approach to Safe Imitation Learning**  
Menda, K., et al. (2018). *EnsembleDAgger: A Bayesian Approach to Safe Imitation Learning*. IROS 2019. arXiv:1807.08364. [link](https://arxiv.org/abs/1807.08364) · PDF: `flight/papers/3_interactive_imitation_robot_gated/03_EnsembleDAgger_1807.08364.pdf`

- *What it does:* EnsembleDAgger: uses disagreement in an ensemble of policies to decide when the expert should take over.
- *For us:* Uncertainty from ensembles, like our V1.

**★★ Fleet-DAgger: Interactive Robot Fleet Learning with Scalable Human Supervision**  
Hoque, R., et al. (2022). *Fleet-DAgger: Interactive Robot Fleet Learning with Scalable Human Supervision*. CoRL 2022. arXiv:2206.14349. [link](https://arxiv.org/abs/2206.14349) · PDF: `flight/papers/3_interactive_imitation_robot_gated/04_Fleet-DAgger_2206.14349.pdf`

- *What it does:* Fleet-DAgger: many robots share a few human supervisors; studies which robot should get help, with a benchmark of allocation policies.
- *For us:* Help as a scarce resource; motivates a context-dependent cost of asking.

**★★ Robot Learning on the Job: Human-in-the-Loop Autonomy and Learning During Deployment**  
Liu, H., et al. (2022). *Robot Learning on the Job: Human-in-the-Loop Autonomy and Learning During Deployment*. RSS 2023. arXiv:2211.08416. [link](https://arxiv.org/abs/2211.08416) · PDF: `flight/papers/3_interactive_imitation_robot_gated/05_Sirius_RobotLearningOnTheJob_2211.08416.pdf`

- *What it does:* Sirius: robots work with human supervisors during deployment, and the interventions become training data.
- *For us:* Human-in-the-loop deployment framing.

**★ Model-Based Runtime Monitoring with Interactive Imitation Learning**  
Liu, H., et al. (2023). *Model-Based Runtime Monitoring with Interactive Imitation Learning*. ICRA 2024. arXiv:2310.17552. [link](https://arxiv.org/abs/2310.17552) · PDF: `flight/papers/3_interactive_imitation_robot_gated/06_Sirius-RM_RuntimeMonitoring_2310.17552.pdf`

- *What it does:* Model-based runtime monitoring: predicts upcoming failures with a learned dynamics model so the human is asked before things go wrong.
- *For us:* Predicting failure ahead of time to trigger help.

## Uncertainty, abstention and clarification in LLMs and agents

The general-AI version: do models know what they know, when should they abstain, and when should they ask a clarifying question?

**★★★ Language Models (Mostly) Know What They Know**  
Kadavath, S., et al. (2022). *Language Models (Mostly) Know What They Know*. arXiv:2207.05221. [link](https://arxiv.org/abs/2207.05221) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/01_Kadavath_LMsKnowWhatTheyKnow_2207.05221.pdf`

- *What it does:* Large language models are reasonably calibrated on multiple-choice questions and can be trained to predict P(I know the answer) before answering.
- *For us:* The LLM analogue of our success predictor V_0: predicting your own success before trying.

**★ Teaching Models to Express Their Uncertainty in Words**  
Lin, S., et al. (2022). *Teaching Models to Express Their Uncertainty in Words*. arXiv:2205.14334. [link](https://arxiv.org/abs/2205.14334) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/02_Lin_UncertaintyInWords_2205.14334.pdf`

- *What it does:* Fine-tunes GPT-3 to state its confidence in words, and those stated confidences are calibrated.
- *For us:* Verbalized confidence as an alternative signal.

**★★ Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation**  
Kuhn, L., et al. (2023). *Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation*. ICLR 2023. arXiv:2302.09664. [link](https://arxiv.org/abs/2302.09664) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/03_SemanticUncertainty_2302.09664.pdf`

- *What it does:* Semantic entropy: sample several answers, cluster them by meaning, and measure entropy over meanings.
- *For us:* The standard sampling-based uncertainty for generation.

**★ Conformal Language Modeling**  
Quach, V., et al. (2023). *Conformal Language Modeling*. ICLR 2024. arXiv:2306.10193. [link](https://arxiv.org/abs/2306.10193) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/04_ConformalLanguageModeling_2306.10193.pdf`

- *What it does:* Conformal prediction for language generation: sample until a calibrated stopping rule says the set contains an acceptable answer.
- *For us:* Coverage guarantees for open-ended outputs.

**★★ Know Your Limits: A Survey of Abstention in Large Language Models**  
Wen, B., et al. (2024). *Know Your Limits: A Survey of Abstention in Large Language Models*. arXiv:2407.18418. [link](https://arxiv.org/abs/2407.18418) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/05_AbstentionSurvey_2407.18418.pdf`

- *What it does:* Survey of abstention in LLMs: when and how models should refuse or defer, from the query, model and human-values perspectives.
- *For us:* Good map of the 'when should an AI say I don't know' literature.

**★ CLAM: Selective Clarification for Ambiguous Questions with Generative Language Models**  
Kuhn, L., et al. (2022). *CLAM: Selective Clarification for Ambiguous Questions with Generative Language Models*. arXiv:2212.07769. [link](https://arxiv.org/abs/2212.07769) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/06_CLAM_2212.07769.pdf`

- *What it does:* CLAM: detects ambiguous questions and asks a clarifying question only when needed.
- *For us:* Selective clarification; one-shot.

**★ Clarify When Necessary: Resolving Ambiguity Through Interaction with LMs**  
Zhang, M. J. Q. and Choi, E. (2023). *Clarify When Necessary: Resolving Ambiguity Through Interaction with LMs*. arXiv:2311.09469. [link](https://arxiv.org/abs/2311.09469) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/07_ClarifyWhenNecessary_2311.09469.pdf`

- *What it does:* Splits 'clarify when necessary' into deciding when to ask, what to ask, and how to use the answer.
- *For us:* Same decomposition we'd need for a richer ask action.

**★★ STaR-GATE: Teaching Language Models to Ask Clarifying Questions**  
Andukuri, C., et al. (2024). *STaR-GATE: Teaching Language Models to Ask Clarifying Questions*. arXiv:2403.19154. [link](https://arxiv.org/abs/2403.19154) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/08_STaR-GATE_2403.19154.pdf`

- *What it does:* STaR-GATE: trains an LLM to ask useful clarifying questions with self-improvement over simulated users.
- *For us:* Learning to ask by optimizing the eventual reward, analogous to RL for help-seeking.

**★★★ HiL-Bench (Human-in-Loop Benchmark): Do Agents Know When to Ask for Help?**  
Trinh, T., et al. (2026). *HiL-Bench (Human-in-Loop Benchmark): Do Agents Know When to Ask for Help?*. arXiv:2604.09408. [link](https://arxiv.org/abs/2604.09408) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/09_HiL-Bench_2604.09408.pdf`

- *What it does:* HiL-Bench: coding-agent tasks with hidden blockers; measures whether agents ask exactly when needed (Ask-F1). Frontier agents ask poorly; RL on the metric helps.
- *For us:* Shows 'knowing when to ask' is still unsolved for general AI agents, which makes the robot version timely.

**★★ Uncertainty Quantification in LLM Agents: Foundations, Emerging Challenges, and Opportunities**  
Oh, C., et al. (2026). *Uncertainty Quantification in LLM Agents: Foundations, Emerging Challenges, and Opportunities*. arXiv:2602.05073. [link](https://arxiv.org/abs/2602.05073) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/10_UQ_LLMAgents_Survey_2602.05073.pdf`

- *What it does:* Survey of uncertainty quantification for LLM agents acting over many steps.
- *For us:* Background for the sequential (multi-step) version of the problem.

**★ ReDAct: Uncertainty-Aware Deferral for LLM Agents**  
Piatrashyn, D., et al. (2026). *ReDAct: Uncertainty-Aware Deferral for LLM Agents*. arXiv:2604.07036. [link](https://arxiv.org/abs/2604.07036) · PDF: `flight/papers/4_llm_uncertainty_abstention_clarification/11_ReDAct_2604.07036.pdf`

- *What it does:* ReDAct: a small LLM agent defers a step to a larger model when its calibrated uncertainty exceeds a threshold.
- *For us:* Deferral in sequential agents, but to another model rather than a person.

## Foundations: deferral, calibration, POMDPs, policies

Classic machine-learning and decision-making tools the project rests on.

**★★ Selective Classification for Deep Neural Networks**  
Geifman, Y. and El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks*. NeurIPS 2017. arXiv:1705.08500. [link](https://arxiv.org/abs/1705.08500) · PDF: `flight/papers/5_foundations_decision_calibration/01_SelectiveClassification_1705.08500.pdf`

- *What it does:* Selective classification: a classifier may abstain, with a guaranteed error rate at a chosen coverage.
- *For us:* The one-shot ancestor of 'ask vs act'.

**★ Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer**  
Madras, D., et al. (2017). *Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer*. NeurIPS 2018. arXiv:1711.06664. [link](https://arxiv.org/abs/1711.06664) · PDF: `flight/papers/5_foundations_decision_calibration/02_Madras_LearningToDefer_1711.06664.pdf`

- *What it does:* Learning to defer: a model learns when to pass a decision to a human whose errors and biases it accounts for.
- *For us:* Origin of the learning-to-defer setup.

**★ Consistent Estimators for Learning to Defer to an Expert**  
Mozannar, H. and Sontag, D. (2020). *Consistent Estimators for Learning to Defer to an Expert*. ICML 2020. arXiv:2006.01862. [link](https://arxiv.org/abs/2006.01862) · PDF: `flight/papers/5_foundations_decision_calibration/03_Mozannar_LearningToDefer_2006.01862.pdf`

- *What it does:* Consistent surrogate losses for learning to defer to an expert.
- *For us:* Theory for deferral.

**★★ On Calibration of Modern Neural Networks**  
Guo, C., et al. (2017). *On Calibration of Modern Neural Networks*. ICML 2017. arXiv:1706.04599. [link](https://arxiv.org/abs/1706.04599) · PDF: `flight/papers/5_foundations_decision_calibration/04_Guo_Calibration_1706.04599.pdf`

- *What it does:* Modern neural networks are overconfident; temperature scaling fixes much of it.
- *For us:* Why we calibrate V0 and V1 before thresholding.

**★ Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles**  
Lakshminarayanan, B., et al. (2016). *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*. NeurIPS 2017. arXiv:1612.01474. [link](https://arxiv.org/abs/1612.01474) · PDF: `flight/papers/5_foundations_decision_calibration/05_DeepEnsembles_1612.01474.pdf`

- *What it does:* Deep ensembles: train several networks and use their spread as uncertainty.
- *For us:* The method behind V1's 5-member ensemble.

**★ Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning**  
Gal, Y. and Ghahramani, Z. (2015). *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning*. ICML 2016. arXiv:1506.02142. [link](https://arxiv.org/abs/1506.02142) · PDF: `flight/papers/5_foundations_decision_calibration/06_MCDropout_1506.02142.pdf`

- *What it does:* MC dropout as approximate Bayesian inference for uncertainty.
- *For us:* Classic uncertainty baseline.

**★★ A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification**  
Angelopoulos, A. N. and Bates, S. (2021). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. arXiv:2107.07511. [link](https://arxiv.org/abs/2107.07511) · PDF: `flight/papers/5_foundations_decision_calibration/07_ConformalTutorial_2107.07511.pdf`

- *What it does:* A tutorial on conformal prediction: distribution-free prediction sets with coverage guarantees.
- *For us:* Needed to read KnowNo, SAFE and FAIL-Detect.

**★★ Shared Autonomy via Hindsight Optimization**  
Javdani, S., et al. (2015). *Shared Autonomy via Hindsight Optimization*. RSS 2015. arXiv:1503.07619. [link](https://arxiv.org/abs/1503.07619) · PDF: `flight/papers/5_foundations_decision_calibration/08_Javdani_SharedAutonomyHindsight_1503.07619.pdf`

- *What it does:* Shared autonomy: the robot keeps a belief over the user's goal and acts with hindsight optimization, a QMDP-like approximation.
- *For us:* A prominent case where a QMDP-style planner works well, matching our finding that QMDP ties full planning.

**★ Trust-Aware Decision Making for Human-Robot Collaboration: Model Learning and Planning**  
Chen, M., et al. (2018). *Trust-Aware Decision Making for Human-Robot Collaboration: Model Learning and Planning*. arXiv:1801.04099. [link](https://arxiv.org/abs/1801.04099) · PDF: `flight/papers/5_foundations_decision_calibration/09_Chen_TrustPOMDP_1801.04099.pdf`

- *What it does:* Trust-POMDP learned from data: the robot infers human trust and plans actions to build it; human-subject studies.
- *For us:* POMDP with a latent human variable, like the trust-aware help paper.

**★ π0: A Vision-Language-Action Flow Model for General Robot Control**  
Black, K., et al. (2024). *π0: A Vision-Language-Action Flow Model for General Robot Control*. arXiv:2410.24164. [link](https://arxiv.org/abs/2410.24164) · PDF: `flight/papers/5_foundations_decision_calibration/10_pi0_2410.24164.pdf`

- *What it does:* π0: a flow-matching vision-language-action model for general robot control.
- *For us:* The policy family we fine-tuned.

**★ π0.5: a Vision-Language-Action Model with Open-World Generalization**  
Physical Intelligence, et al. (2025). *π0.5: a Vision-Language-Action Model with Open-World Generalization*. arXiv:2504.16054. [link](https://arxiv.org/abs/2504.16054) · PDF: `flight/papers/5_foundations_decision_calibration/11_pi05_2504.16054.pdf`

- *What it does:* π0.5: π0 trained with co-training for open-world generalization.
- *For us:* The exact model we fine-tuned with LoRA.

## Standard references without a PDF here

- Kaelbling, L. P., Littman, M. L. and Cassandra, A. R. (1998). *Planning and Acting in Partially Observable Stochastic Domains*. Artificial Intelligence 101.
- Littman, M. L., Cassandra, A. R. and Kaelbling, L. P. (1995). *Learning Policies for Partially Observable Environments: Scaling Up*. ICML 1995 (introduces QMDP).
- Ernst, D., Geurts, P. and Wehenkel, L. (2005). *Tree-Based Batch Mode Reinforcement Learning*. JMLR 6 (fitted Q-iteration).
- Platt, J. (1999). *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods*. Advances in Large Margin Classifiers (Platt scaling).
- Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Oquab, M., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*. arXiv:2304.07193.
