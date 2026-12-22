# Contents

- [Psionic: ML From Scratch](README.md)
- [Foreword](foreword.md)
- [Introduction: Architecture of Psionic](introduction.md)
- [Reading paths and track guide](reading-paths.md)
- [Full table of contents and prerequisites](PLAN.md)

## I. Small numbers, real contracts

- [1. Learning a number](ch001-learning-a-number.md)
- [2. Shapes and storage](ch002-shapes-and-storage.md)
- [3. A tensor is a view of memory](ch003-a-tensor-is-a-view-of-memory.md)
- [4. Numbers and matrices](ch004-numbers-and-matrices.md)
- [5. A standard library of tensor operators](ch005-a-standard-library-of-tensor-operators.md)
- [6. One tensor, several devices and dtypes](ch006-one-tensor-several-devices-and-dtypes.md)

## II. Open weights early: Elephant and Mammoth

- [7. Reading original weights](ch007-reading-original-weights.md)
- [8. Models travel between frameworks](ch008-models-travel-between-frameworks.md)
- [9. Text becomes a model request](ch009-text-becomes-a-model-request.md)
- [10. Attention without training](ch010-attention-without-training.md)
- [11. A hybrid sequence model](ch011-a-hybrid-sequence-model.md)
- [12. Decisions have a different mask](ch012-decisions-have-a-different-mask.md)
- [13. Read the options](ch013-read-the-options.md)
- [14. Execute Elephant](ch014-execute-elephant.md)
- [15. Execute Mammoth](ch015-execute-mammoth.md)
- [16. Are the probabilities any good?](ch016-are-the-probabilities-any-good.md)
- [17. Qualify honestly](ch017-qualify-honestly.md)

## III. A live decision API

- [18. Time a decision](ch018-time-a-decision.md)
- [19. Keep the model resident](ch019-keep-the-model-resident.md)
- [20. Serve `/v1/systemone`](ch020-serve-systemone.md)
- [21. The protobuf wire](ch021-the-protobuf-wire.md)
- [22. Run it live](ch022-run-it-live.md)
- [23. Make the numbers move](ch023-make-the-numbers-move.md)

## IV. A first mesh of Pylons

- [24. A Pylon answers decisions](ch024-a-pylon-answers-decisions.md) — first mesh chapter
- [25. The API fans out](ch025-the-api-fans-out.md)
- [26. Check the mesh](ch026-check-the-mesh.md)
- [27. A public mesh](ch027-a-public-mesh.md)
- [28. A decision arrives while play continues](ch028-a-decision-arrives-while-play-continues.md)
- [29. A guard asks a Pylon](ch029-a-guard-asks-a-pylon.md) — partly implemented
- 30–32: moved to Everglade, chapters 34–36

## V. Make execution measurable, parallel and portable

- [33. Measure the work and plan the memory](ch033-measure-the-work-and-plan-the-memory.md) — partly implemented
- [34. Benchmark against llama.cpp and cuBLAS](ch034-benchmark-against-llama-cpp-and-cublas.md) — partly implemented
- [35. Use every core](ch035-use-every-core.md) — partly implemented
- [36. Many questions at once](ch036-many-questions-at-once.md)
- [37. A Coax compute subset](ch037-a-coax-compute-subset.md) — first device chapter
- [38. A tensor program becomes an execution plan](ch038-a-tensor-program-becomes-an-execution-plan.md)
- [39. Compile a general tensor program](ch039-compile-a-general-tensor-program.md)
- [40. Add your own operator](ch040-add-your-own-operator.md)
- [41. Attention in tiles](ch041-attention-in-tiles.md) — partly implemented
- [42. DeltaNet in chunks](ch042-deltanet-in-chunks.md) — partly implemented
- [43. Fuse and replay](ch043-fuse-and-replay.md) — partly implemented
- [44. Elephant on CUDA](ch044-elephant-on-cuda.md)
- [45. Share the card](ch045-share-the-card.md)
- [46. Mammoth on CUDA](ch046-mammoth-on-cuda.md)
- [47. Elephant on Metal](ch047-elephant-on-metal.md)
- [48. Integer matrix products](ch048-integer-matrix-products.md) — partly implemented
- [49. Read a GGUF file](ch049-read-a-gguf-file.md)
- [50. Quantized weights and caches](ch050-quantized-weights-and-caches.md) — partly implemented
- [51. K-quants and lattice quants](ch051-k-quants-and-lattice-quants.md) — partly implemented

## VI. Useful inference beyond decisions

- [52. Tokenizers and chat templates](ch052-tokenizers-and-chat-templates.md)
- [53. Choosing the next token](ch053-choosing-the-next-token.md) — partly implemented
- [54. Search the Coax book](ch054-search-the-coax-book.md)
- [55. Search without scanning everything](ch055-search-without-scanning-everything.md) — partly implemented
- [56. Rerank the candidates](ch056-rerank-the-candidates.md) — partly implemented
- [57. Answer from current sources](ch057-answer-from-current-sources.md) — partly implemented
- [58. Continue a passage](ch058-continue-a-passage.md)
- [59. Run in the browser](ch059-run-in-the-browser.md) — partly implemented

## VII. An open reasoning model: gpt-oss

- [60. Original MXFP4 weights](ch060-original-mxfp4-weights.md) — first gpt-oss branch chapter
- [61. A few experts, then a router](ch061-a-few-experts-then-a-router.md)
- [62. Attention with sinks and a window](ch062-attention-with-sinks-and-a-window.md)
- [63. The harmony format](ch063-the-harmony-format.md)
- [64. Execute gpt-oss-20b](ch064-execute-gpt-oss-20b.md)
- [65. Original weights stay on the GPU](ch065-original-weights-stay-on-the-gpu.md)
- [66. A complete CUDA decoder](ch066-a-complete-cuda-decoder.md)
- [67. Prefill together](ch067-prefill-together.md)
- [68. Coax kernels cooperate](ch068-coax-kernels-cooperate.md) — partly implemented
- [69. Original MXFP4 products use matrix hardware](ch069-original-mxfp4-products-use-matrix-hardware.md) — partly implemented
- [70. Replay the device program](ch070-replay-the-device-program.md)
- [71. Throughput is a gate](ch071-throughput-is-a-gate.md) — partly implemented
- [72. gpt-oss-20b on Metal](ch072-gpt-oss-on-metal.md)
- [73. Execute gpt-oss-120b](ch073-execute-gpt-oss-120b.md)
- [74. Fit 120b on the right device](ch074-fit-120b-on-the-right-device.md) — partly implemented
- [75. Let the small model guess](ch075-let-the-small-model-guess.md)
- [76. Verify a draft block in parallel](ch076-verify-a-draft-block-in-parallel.md) — partly implemented
- [77. Call a tool](ch077-call-a-tool.md)
- [78. Device generation calls a tool](ch078-device-generation-calls-a-tool.md) — partly implemented
- [79. Serve Responses](ch079-serve-responses.md)
- [80. Two models, one card](ch080-two-models-one-card.md)

## VIII. Mistral models, from Ministral to Le Chonk

- [81. Execute Ministral 4](ch081-execute-ministral-4.md) — partly implemented
- [82. Original FP8 weights](ch082-original-fp8-weights.md) — partly implemented
- [83. A coding agent](ch083-a-coding-agent.md) — partly implemented
- [84. Attention through a latent](ch084-attention-through-a-latent.md) — partly implemented
- [85. Execute Mistral Small 7](ch085-execute-mistral-small-7.md) — partly implemented
- [86. Sparse attention and shared layers](ch086-sparse-attention-and-shared-layers.md) — partly implemented
- [87. The model's own draft head](ch087-the-models-own-draft-head.md) — partly implemented

## IX. DeepSeek, natively

- [88. Execute a DeepSeek R1 distill](ch088-execute-a-deepseek-r1-distill.md)
- [89. DeepSeek’s front door](ch089-deepseeks-front-door.md)
- [90. Execute DeepSeek V2-Lite](ch090-execute-deepseek-v2-lite.md)
- [91. Routers that balance themselves](ch091-routers-that-balance-themselves.md)
- [92. Compressed and shared attention](ch092-compressed-and-shared-attention.md)
- [93. Many residual streams](ch093-many-residual-streams.md)
- [94. Memory by lookup](ch094-memory-by-lookup.md)
- [95. V4.1's expert weights](ch095-v41s-expert-weights.md)
- [96. Hot experts in fast memory](ch096-hot-experts-in-fast-memory.md)
- [97. Prefill layer by layer](ch097-prefill-layer-by-layer.md)
- [98. Pack the cache exactly](ch098-pack-the-cache-exactly.md)
- [99. A decode step with no host waits](ch099-a-decode-step-with-no-host-waits.md) — partly implemented
- [100. Execute DeepSeek V4.1 Flash on one machine](ch100-execute-deepseek-v41-flash-on-one-machine.md) — partly implemented
- [101. Maya's recipe: V4.1 Flash on one card](ch101-mayas-recipe-v41-flash-on-one-card.md) — partly implemented
- [102. Verify drafts by expected gain](ch102-verify-drafts-by-expected-gain.md) — partly implemented

## X. Learn with the operations we already own

- [103. Learning with arrays](ch103-learning-with-arrays.md) — first learning chapter
- [104. Gradients as a program](ch104-gradients-as-a-program.md)
- [105. Make a model fail, then find out why](ch105-make-a-model-fail-then-find-out-why.md)
- [106. Differentiate any tensor program](ch106-differentiate-any-tensor-program.md)
- [107. Transform functions, not just tensors](ch107-transform-functions-not-just-tensors.md) — composable graph-function derivatives and batching
- [108. Choose the next example to learn from](ch108-choose-the-next-example-to-learn-from.md) — uncertainty, diversity and mixed label buying against random selection, judged by a noise floor
- [109. Learn a physical system](ch109-learn-a-physical-system.md) — own RK4 dynamics, learned surrogate and held-out rollouts
- [110. A grid world that learns, plans and recovers](ch110-a-grid-world-that-learns-plans-and-recovers.md) — partly implemented
- [111. Recover the physics from the motion](ch111-recover-the-physics-from-the-motion.md) — exact-solver gradients and identifiable motion
- [112. Bytes and a small language model](ch112-bytes-and-a-small-language-model.md)
- [113. Differentiate a decoder](ch113-differentiate-a-decoder.md)
- [114. Compile the backward pass](ch114-compile-the-backward-pass.md) — partly implemented
- [115. Train the whole tiny decoder](ch115-train-the-whole-tiny-decoder.md)
- [116. Train within a memory budget](ch116-train-within-a-memory-budget.md) — partly implemented
- [117. Models are compositions of modules](ch117-models-are-compositions-of-modules.md) — partly implemented
- [118. One trainer for every model](ch118-one-trainer-for-every-model.md) — partly implemented
- [119. Change an activation, change the answer](ch119-change-an-activation-change-the-answer.md)

## XI. Data, tokenizers, state and optimization

- [120. Data and resumable state](ch120-data-and-resumable-state.md)
- [121. Feed the accelerator](ch121-feed-the-accelerator.md) — partly implemented
- [122. A checkpoint holds the whole experiment](ch122-a-checkpoint-holds-the-whole-experiment.md)
- [123. Learn a tokenizer](ch123-learn-a-tokenizer.md)
- [124. AdamW, Muon and explicit precision](ch124-adamw-and-explicit-precision.md)
- [125. Execute the pinned nanochat GPT](ch125-execute-the-pinned-nanochat-gpt.md)

## XII. Rebuild nanochat, then extend the training pipeline

- [126. Execute nanochat exactly](ch126-execute-nanochat-exactly.md) — partly implemented
- [127. Differentiate nanochat](ch127-differentiate-nanochat.md)
- [128. A complete pretraining run](ch128-a-complete-pretraining-run.md) — partly implemented
- [129. Train a whole model on one GPU](ch129-train-a-whole-model-on-one-gpu.md) — partly implemented
- [130. Profile a training step](ch130-profile-a-training-step.md) — partly implemented
- [131. Train the same model eager and compiled](ch131-train-the-same-model-eager-and-compiled.md) — partly implemented
- [132. Train across devices](ch132-train-across-devices.md) — partly implemented
- [133. A tensor spread over devices](ch133-a-tensor-spread-over-devices.md) — partly implemented
- [134. Data-parallel training](ch134-data-parallel-training.md) — partly implemented
- [135. Fully sharded training](ch135-fully-sharded-training.md) — partly implemented
- [136. Supervised conversations and tools](ch136-supervised-conversations-and-tools.md) — partly implemented
- [137. Continued pretraining and task adaptation](ch137-continued-pretraining-and-task-adaptation.md) — partly implemented
- [138. Preferences and reward models](ch138-preferences-and-reward-models.md) — partly implemented
- [139. Learn from rollouts](ch139-learn-from-rollouts.md) — partly implemented
- [140. Post-train a decision model](ch140-post-train-a-decision-model.md) — partly implemented
- [141. Distill Mammoth into Elephant](ch141-distill-mammoth-into-elephant.md) — partly implemented

## XIII. Images become features and latent representations

- [142. Pixels, convolutions and patches](ch142-pixels-convolutions-and-patches.md) — partly implemented
- [143. Elephant and Mammoth see](ch143-elephant-and-mammoth-see.md) — partly implemented
- [144. See with C-RADIO](ch144-see-with-c-radio.md) — partly implemented
- [145. Compress and reconstruct an image](ch145-compress-and-reconstruct-an-image.md) — partly implemented
- [146. Noise, diffusion and flow](ch146-noise-diffusion-and-flow.md)

## XIV. Motion for Metaverse

- [147. Poses have conventions](ch147-poses-have-conventions.md)
- [148. Motion tokens become poses](ch148-motion-tokens-become-poses.md) — partly implemented
- [149. Execute MotionBricks](ch149-execute-motionbricks.md) — partly implemented
- 150: moved to Metaverse Engine, chapter 104

## XV. Audio becomes words, and words become audio

- [151. Waveforms and spectral features](ch151-waveforms-and-spectral-features.md) — partly implemented
- [152. A speech encoder](ch152-a-speech-encoder.md) — partly implemented
- [153. Transcribe with Parakeet](ch153-transcribe-with-parakeet.md)
- [154. Transcribe while someone speaks](ch154-transcribe-while-someone-speaks.md)
- [155. Speak the answer](ch155-speak-the-answer.md) — partly implemented

## XVI. Fields, geometry and physical prediction

- [156. A spectral neural operator](ch156-a-spectral-neural-operator.md)
- [157. Learn Darcy flow](ch157-learn-darcy-flow.md)
- [158. A field around a shape](ch158-a-field-around-a-shape.md)
- [159. Learn a scene from its views](ch159-learn-a-scene-from-its-views.md) — partly implemented
- [160. Execute DoMINO](ch160-execute-domino.md) — partly implemented
- [161. Forecast on a sphere](ch161-forecast-on-a-sphere.md) — partly implemented

## XVII. More sequence architectures

- [162. A recurrence you can inspect](ch162-a-recurrence-you-can-inspect.md)
- [163. Execute Nemotron Nano](ch163-execute-nemotron-nano.md) — partly implemented
- [164. Execute Nemotron Lightning](ch164-execute-nemotron-lightning.md) — partly implemented

## XVIII. World models and embodied policies

- [165. Sequences of observations](ch165-sequences-of-observations.md) — partly implemented
- [166. One complete Cosmos3-Edge path](ch166-one-complete-cosmos3-edge-path.md) — partly implemented
- [167. Command a robot](ch167-command-a-robot.md) — runnable position/pose IK, linearized posture projection, rest-to-rest timing, PD gains, short owned Euler loop, nonlinear control measurements, bounded gain study (no qualified family) and scheduled PD (original cases and two frozen C/D poses; no-contact SDK/own parity)
- [168. Imitation before robotics scale](ch168-imitation-before-robotics-scale.md) — first robotics chapter: owned simulation and original NVIDIA data
- [169. Execute a GR00T policy](ch169-execute-a-groot-policy.md) — original learned VLA on Metal, bounded prepared-observation profile
- [170. Close the simulated control loop](ch170-close-the-simulated-control-loop.md) — genuine GR00T/Panda SDK evaluation plus a first 9-action neural prefix with owned controller samples and exact physics replay
- [171. Learn a gait in many worlds](ch171-learn-a-gait-in-many-worlds.md) — runnable GAE/Gaussian and scalar-LQR PPO; all three 512-batch continuations meet fixed goals, gait planned

## XIX. Host inference in production

- [172. Benchmark a service, not a kernel](ch172-benchmark-a-service-not-a-kernel.md) — first production-hosting chapter
- [173. Serve a model with an honest capability](ch173-serve-a-model-with-an-honest-capability.md) — partly implemented
- [174. Clients, streams and background jobs](ch174-clients-streams-and-background-jobs.md) — partly implemented
- [175. Continuous batching and a fair scheduler](ch175-continuous-batching-and-a-fair-scheduler.md) — partly implemented
- [176. Paged state and a tiered prefix cache](ch176-paged-state-and-a-tiered-prefix-cache.md) — partly implemented
- [177. Route, queue and scale replicas](ch177-route-queue-and-scale-replicas.md) — partly implemented
- [178. Start fast](ch178-start-fast.md) — partly implemented
- [179. Ship without downtime](ch179-ship-without-downtime.md) — partly implemented
- [180. Observe, meter and price](ch180-observe-meter-and-price.md) — partly implemented
- [181. Survive failures](ch181-survive-failures.md) — partly implemented
- [182. Disaggregate prefill and decode](ch182-disaggregate-prefill-and-decode.md) — partly implemented
- [183. Split a model across devices](ch183-split-a-model-across-devices.md) — partly implemented
- [184. A pipeline of models](ch184-a-pipeline-of-models.md) — partly implemented
- [185. A decision model steers voice](ch185-a-decision-model-steers-voice.md) — partly implemented

## XX. Inference across a mesh

- [186. Split a model into stages](ch186-split-a-model-into-stages.md) — partly implemented
- [187. Stage packages](ch187-stage-packages.md) — partly implemented
- [188. Peers, transport and discovery](ch188-peers-transport-and-discovery.md) — partly implemented
- [189. Place the model](ch189-place-the-model.md) — partly implemented
- [190. Stage lifecycle and fencing](ch190-stage-lifecycle-and-fencing.md) — partly implemented
- [191. Experts across machines and from disk](ch191-experts-across-machines-and-from-disk.md) — partly implemented
- [192. Route by saved work](ch192-route-by-saved-work.md) — partly implemented
- [193. Compress activations exactly](ch193-compress-activations-exactly.md) — partly implemented
- [194. Who can read the prompt](ch194-who-can-read-the-prompt.md) — partly implemented
- [195. Check a peer's work](ch195-check-a-peers-work.md) — partly implemented
- [196. Work with Mesh-LLM](ch196-work-with-mesh-llm.md) — partly implemented
- [197. DeepSeek V4.1 Flash across stages](ch197-deepseek-v41-flash-across-stages.md) — partly implemented
- [198. Mistral Large 4 across a mesh](ch198-mistral-large-4-across-a-mesh.md) — partly implemented
- [199. Le Chonk across a mesh](ch199-le-chonk-across-a-mesh.md) — partly implemented

## XXI. Serving a harness

- 200–214, 251, 252: moved to [Coder: Coding Agents From Scratch](https://github.com/OpenAgentsInc/openagents/blob/main/books/coder/SUMMARY.md), chapters 1–8 and 14–22

## XXII. Decisions in production

- [215. Fit our own calibration, and refuse a stale one](ch215-fit-our-own-calibration.md)
- [216. Thresholds from written costs](ch216-thresholds-from-written-costs.md)
- [217. Record readings, join outcomes, watch drift](ch217-record-readings-join-outcomes-watch-drift.md)
- [218. A Pylon checks itself before serving](ch218-a-pylon-checks-itself-before-serving.md)
- [219. How far apart may two honest answers be?](ch219-how-far-apart-may-two-honest-answers-be.md)
- [220. Read a bounded ONNX graph](ch220-read-a-bounded-onnx-graph.md)
- [221. Write a bounded ONNX graph](ch221-write-a-bounded-onnx-graph.md)
- [222. A decision in milliseconds](ch222-a-decision-in-milliseconds.md) — partly implemented
- [223. Distill Elephant into a small router](ch223-distill-elephant-into-a-small-router.md) — partly implemented
- [224. Shadow a new model, then promote it](ch224-shadow-a-new-model-then-promote-it.md)
- [225. Learn which model to call](ch225-learn-which-model-to-call.md)

## XXIII. Programs compiled into weights

- [226. A machine whose state is a trace](ch226-a-machine-whose-state-is-a-trace.md)
- [227. Attention as exact memory](ch227-attention-as-exact-memory.md)
- [228. Arithmetic and branches from ReLU](ch228-arithmetic-and-branches-from-relu.md)
- [229. Compile a gate graph into a block](ch229-compile-a-gate-graph-into-a-block.md)
- [230. A harness that catches the compiler](ch230-a-harness-that-catches-the-compiler.md)
- [231. An interpreter in weights, or one program in weights](ch231-an-interpreter-in-weights-or-one-program-in-weights.md)
- [232. Decode in logarithmic time](ch232-decode-in-logarithmic-time.md)
- [233. From hard-max to softmax](ch233-from-hard-max-to-softmax.md)
- [234. Exact replay as a verification class](ch234-exact-replay-as-a-verification-class.md)
- [235. Can gradient descent learn exact execution?](ch235-can-gradient-descent-learn-exact-execution.md)
- [236. A frozen exact core with a learned interface](ch236-a-frozen-exact-core-with-a-learned-interface.md)
- [237. Composable weight modules](ch237-composable-weight-modules.md)
- [238. Pay for verified work](ch238-pay-for-verified-work.md)

## XXIV. Measure, then improve

- [239. A suite is three digests](ch239-a-suite-is-three-digests.md)
- [240. How far a metric moves by itself](ch240-how-far-a-metric-moves-by-itself.md)
- [241. Gates that can say unverifiable](ch241-gates-that-can-say-unverifiable.md)
- [242. Environments with checkers](ch242-environments-with-checkers.md)
- [243. Fit settings on recorded answers](ch243-fit-settings-on-recorded-answers.md)
- [244. Search a policy, cheapest first](ch244-search-a-policy-cheapest-first.md)
- [245. Reflective prompt evolution](ch245-reflective-prompt-evolution.md) — partly implemented
- [246. Judges are components](ch246-judges-are-components.md) — partly implemented
- [247. Outcomes become training rows](ch247-outcomes-become-training-rows.md)
- [248. Is the loop improving?](ch248-is-the-loop-improving.md)
- [249. An agent optimizes a Psionic kernel](ch249-an-agent-optimizes-a-psionic-kernel.md)
- [250. Can someone use Psionic instead of PyTorch?](ch250-can-someone-use-psionic-instead-of-pytorch.md) — partly implemented

## XXV. Weight-space programming

- [253. Read and repair a model's weights](ch253-read-and-repair-a-models-weights.md)
- [254. Write a network from a specification](ch254-write-a-network-from-a-specification.md)
- [255. Edit an original language model](ch255-edit-an-original-language-model.md)

## XXVI. Build and teach a small robot

- [256. Build and teach a small robot](ch256-build-and-teach-a-small-robot.md) — design draft
- [257. A robot description becomes an experiment](ch257-a-robot-description-becomes-an-experiment.md)
- [258. A servo that behaves like the motor](ch258-a-servo-that-behaves-like-the-motor.md)
- [259. Rollouts from independent worlds](ch259-rollouts-from-independent-worlds.md) — partly implemented
- [260. Train a neural walking policy](ch260-train-a-neural-walking-policy.md) — design draft
- [261. Teach skills and switch between them](ch261-teach-skills-and-switch-between-them.md) — design draft
- [262. Walk by what the robot sees](ch262-walk-by-what-the-robot-sees.md) — design draft
- [263. Export a policy and supervise its steps](ch263-export-a-policy-and-supervise-its-steps.md) — design draft
- [264. Run the policy on a real robot](ch264-run-the-policy-on-a-real-robot.md) — design draft
- [265. A course, a flock and a repeatable result](ch265-a-course-a-flock-and-a-repeatable-result.md) — design draft

## XXVII. Looped transformers: Inkling 2 Mini

- [266. Original NVFP4 and MXFP8 weights](ch266-original-nvfp4-and-mxfp8-weights.md)
- [267. A looped MoE transformer](ch267-a-looped-moe-transformer.md)
- [268. Execute Inkling 2 Mini on CPU](ch268-execute-inkling-2-mini-on-cpu.md)
- [269. Inkling 2 Mini on Metal](ch269-inkling-2-mini-on-metal.md)
- [270. Tool calls and Responses for Inkling 2 Mini](ch270-tool-calls-and-responses-for-inkling-2-mini.md)
- [271. Run Inkling 2 Mini in OpenAgents Desktop](ch271-run-inkling-2-mini-in-openagents-desktop.md)

## XXVIII. Decentralized training on Pylons

- [272. Bounded training windows and Local-SGD / DiLoCo](ch272-bounded-training-windows-and-diloco.md)
- [273. Six-tier Byzantine verification for public training](ch273-byzantine-verification-for-public-training.md)
- [274. The Quarantine Optimizer and atomic lineage rollback](ch274-the-quarantine-optimizer.md)

## XXIX. Open hybrid models from scratch: Olmicro

- [275. Olmicro architecture, pins and tokenizer](ch275-olmicro-architecture-and-pinning.md)
- [276. Execute Olmicro on CPU, Metal and CUDA](ch276-execute-olmicro-on-cpu-metal-and-cuda.md)
- [277. Differentiate Gated DeltaNet and NoPE blocks](ch277-differentiate-gated-deltanet-and-nope-blocks.md) — partly implemented
- [278. Pretrain Olmicro from scratch to parity](ch278-pretrain-olmicro-from-scratch-to-parity.md) — partly implemented
- [279. Midtraining, 64K long context and evaluation parity](ch279-midtraining-long-context-and-eval-parity.md) — partly implemented
- [280. Split Olmicro across a Pylon swarm](ch280-split-olmicro-across-a-pylon-swarm.md) — partly implemented
- [281. Zero-SFT RLVR and compiler-guided post-training](ch281-zero-sft-rlvr-and-compiler-guided-post-training.md) — partly implemented
- [282. Extend Olmicro: depth looping, MoE upcycling and ultra-long context](ch282-extend-olmicro-beyond-its-baseline.md) — partly implemented
- [283. Exact compiled cores and weight-space surgery on Olmicro](ch283-exact-cores-and-weight-space-surgery-on-olmicro.md) — partly implemented
- [284. Ship local Olmicro specialists, FIM and speculative drafters](ch284-ship-local-olmicro-specialists-and-drafters.md) — partly implemented

## XXX. Scaling laws and pretraining economics

- [285. Scaling laws, isoFLOP curves and compute allocation](ch285-scaling-laws-isoflop-and-compute-allocation.md) — design draft
- [286. IsoFLOP parabolas, over-training and MoE scaling laws](ch286-isoflop-parabolas-overtraining-and-moe-scaling-laws.md) — design draft
- [287. Downstream benchmark predictability and pretraining vs. test-time compute](ch287-downstream-predictability-and-pretraining-vs-test-time-compute.md) — design draft

## XXXI. Pretraining corpora, attribution, multilingual, synthesis and curricula

- [288. Pretraining corpora, deduplication and quality filtering](ch288-pretraining-corpora-deduplication-and-filtering.md) — design draft
- [289. MinHash, LSH and semantic deduplication at trillion-token scale](ch289-minhash-lsh-and-semantic-deduplication-at-trillion-scale.md) — design draft
- [290. Quality classifiers, perplexity filtering and decontamination forensics](ch290-quality-classifiers-perplexity-filtering-and-decontamination.md) — design draft
- [291. Data attribution, influence functions, memorization physics and grokking](ch291-data-attribution-influence-memorization-and-grokking.md) — design draft
- [292. Multilingual, cross-script, structured-table and temporal pretraining](ch292-multilingual-cross-script-structured-and-temporal-pretraining.md) — design draft
- [293. Synthetic pretraining corpora, formal verifiers and collapse-free loops](ch293-synthetic-pretraining-corpora-verifiers-and-collapse-free-loops.md) — design draft
- [294. Code and math pretraining: execution traces, git histories and formal corpora](ch294-code-and-math-pretraining-execution-traces-and-formal-corpora.md) — design draft
- [295. Data mixtures, curricula and packed sequences](ch295-data-mixtures-curricula-and-packed-sequences.md) — design draft
- [296. DoReMi, RegMix, annealing curricula and online batch selection](ch296-doremi-regmix-annealing-and-online-batch-selection.md) — design draft

## XXXII. Tokenization, byte-latent patching and conditional memory

- [297. Modern tokenizers, superwords and n-gram embeddings](ch297-modern-tokenizers-superwords-and-ngram-embeddings.md) — design draft
- [298. BPE, Unigram LM, SuperBPE and byte-latent dynamic patching](ch298-bpe-unigram-superbpe-and-byte-latent-patching.md) — design draft
- [299. Hashed n-gram embeddings and Engram conditional memory](ch299-hashed-ngram-embeddings-and-engram-conditional-memory.md) — design draft

## XXXIII. Frontier architectures: attention, hybrids, latent thought, MoE and multimodality

- [300. Attention variants, SSM hybrids and long-context positioning](ch300-attention-variants-ssm-hybrids-and-long-context.md) — design draft
- [301. Multi-Head Latent Attention (MLA) and Native Sparse Attention (NSA)](ch301-multi-head-latent-attention-and-native-sparse-attention.md) — design draft
- [302. Gated DeltaNet, SSM hybrids, TTT layers and Titans neural memory](ch302-gated-deltanet-ssm-hybrids-ttt-and-titans-memory.md) — design draft
- [303. Sparse MoE routing, multi-token prediction and depth architectures](ch303-sparse-moe-routing-multi-token-and-recurrent-depth.md) — design draft
- [304. Auxiliary-loss-free MoE, Multi-Token Prediction, mHC and block diffusion](ch304-auxiliary-loss-free-moe-mtp-mhc-and-block-diffusion.md) — design draft
- [305. Latent-thought recurrence, patch autoregression, JEPAs and denoising](ch305-latent-thought-patch-autoregression-jepas-and-objectives.md) — design draft
- [306. Multimodal early-fusion: native vision, video, audio and action tokens](ch306-multimodal-early-fusion-vision-audio-and-interleaved-pretraining.md) — design draft

## XXXIV. Initialization, optimizers, transfer, narrow precision, BitNet and MatFormer

- [307. Initialization geometry, rotational equilibrium, warmup and sharpness](ch307-initialization-rotational-equilibrium-warmup-and-sharpness.md) — design draft
- [308. Optimizers, hyperparameter transfer and learning-rate schedules](ch308-optimizers-hyperparameter-transfer-and-lr-schedules.md) — design draft
- [309. Muon, Shampoo, SOAP and second-order preconditioning](ch309-muon-shampoo-soap-and-second-order-preconditioning.md) — design draft
- [310. μP, CompleteP, WSD schedules and critical batch-size transfer](ch310-mup-completep-wsd-schedules-and-critical-batch-size.md) — design draft
- [311. Optimizer internals: 8-bit/FP4 moments, sharded Muon/SOAP and zero-stall offload](ch311-optimizer-internals-sharded-states-fp8-moments-and-async-cpu-offload.md) — design draft
- [312. Low-precision pretraining and training stability](ch312-low-precision-pretraining-and-training-stability.md) — design draft
- [313. FP8, FP4 Hadamard rotation, stochastic rounding and loss-spike forensics](ch313-fp8-fp4-hadamard-stochastic-rounding-and-spike-forensics.md) — design draft
- [314. Ternary 1.58-bit BitNet, Matryoshka elastic and subspace pretraining](ch314-ternary-bitnet-matryoshka-elastic-and-subspace-pretraining.md) — design draft

## XXXV. Distributed parallelism, datacenter fabrics, streaming I/O and silicon co-design

- [315. Five-dimensional parallelism and fused training kernels](ch315-five-dimensional-parallelism-and-training-kernels.md) — design draft
- [316. FSDP2, Tensor, Context, DualPipe and Expert Parallelism](ch316-fsdp2-tensor-context-dualpipe-and-expert-parallelism.md) — design draft
- [317. FlashAttention-3/4, chunked cross-entropy, GEMM epilogues and fleet reliability](ch317-flashattention-chunked-ce-gemm-epilogues-and-fleet-reliability.md) — design draft
- [318. Datacenter fabrics, collectives, streaming shuffle and thermal/power ops](ch318-datacenter-fabrics-collectives-streaming-io-and-power-ops.md) — design draft
- [319. Million-token training systems: varlen load balancing, activation offload and CP+PP](ch319-long-context-systems-varlen-packing-kv-offload-and-million-token-training.md) — design draft
- [320. Hardware-aware architecture co-design across Hopper, Blackwell, Cloud TPU and Apple Metal](ch320-hardware-aware-architecture-co-design-for-hopper-blackwell-tpu-and-metal.md) — design draft

## XXXVI. Mid-training, Minitron/NAS, evaluation, forensics and the flagship blueprint

- [321. Mid-training engineering: 1M context extension, capability injection and model soups](ch321-mid-training-annealing-long-context-extension-and-checkpoint-merging.md) — design draft
- [322. Model upcycling, structured Minitron pruning, NAS and distillation](ch322-model-upcycling-width-depth-growth-and-architecture-distillation.md) — design draft
- [323. Pretraining evaluation, interpretability and automated ML research](ch323-pretraining-evaluation-interpretability-and-automated-rd.md) — design draft
- [324. BPB harnesses, SAE circuits, speculative drafters and autonomous ML R&D](ch324-bpb-harnesses-sae-circuits-drafters-and-autonomous-ml-rd.md) — design draft
- [325. Pretraining forensics: 25 silent bugs, telemetry triage and replay](ch325-pretraining-forensics-silent-bugs-determinism-and-reproducibility-audits.md) — design draft
- [326. End-to-end frontier pretraining blueprint: from 100M proxy ladder to flagship](ch326-end-to-end-frontier-pretraining-blueprint-from-100m-proxy-to-flagship.md) — design draft

## XXXVII. Frontier production engines, Cloud TPUs, scale post-training and security

- [327. Qwen4-35B-A3B: Hyper-Connections, zero-VRAM PLE, QSA and 5-subsystem rollback](ch327-qwen4-hyper-connections-ple-qsa-and-rollback.md) — design draft
- [328. Parallel block-diffusion decoding: DFlash-2, SuffixDrafter and 2D control](ch328-parallel-block-diffusion-dflash2-and-speculation-control.md) — design draft
- [329. Muse-Glimmer-1.5 and PG15A surgical null-space weight editing](ch329-glimmer-and-pg15a-surgical-null-space-lora.md) — design draft
- [330. Whole-program Cloud TPU compilers: Coax to StableHLO, OpenXLA PJRT and Ergo 1.1T](ch330-cloud-tpu-stablehlo-pjrt-and-ergo-1t.md) — design draft
- [331. Scale post-training: GSPO, MoE Routing Replay, ATIF sandboxes and MOPD](ch331-post-training-at-scale-gspo-routing-replay-and-mopd.md) — design draft
- [332. Conversational audio and streaming multilingual ASR: CSM dual-AR RVQ and Cohere-ASR](ch332-conversational-audio-csm-rvq-and-multilingual-asr.md) — design draft
- [333. Signed tensor manifests, post-quantum model provenance and confidential TEE serving](ch333-signed-tensor-manifests-post-quantum-and-tee-serving.md) — design draft
- [334. Deterministic Wasm execution in weights and clean-room training provenance](ch334-deterministic-wasm-in-weights-and-clean-room-provenance.md) — design draft

## Appendices

- [A. Floating-point, block-scaled and quantized formats](appendix-a-formats-and-numerics.md)
- [B. Hardware roofline and backend reference](appendix-b-hardware-and-backends.md)
- [C. Pinned model targets and production engines](appendix-c-model-and-engine-catalog.md)
- [D. Glossary of ML, pretraining and Psionic terms](appendix-d-glossary.md)
- [E. Specifications, verification records and sources](appendix-e-sources.md)

See [Reading paths and track guide](reading-paths.md) for curated routes by goal and [Full table of contents and prerequisites](PLAN.md) for the complete dependency map across all 37 parts and 334 chapters.
Chapters 1–199, 215–250, 253–255, 257–259, and 266–284 have runnable code (30–32 moved to Everglade, 150 moved to Metaverse Engine, and 200–214 and 251–252 moved to [Coder](https://github.com/OpenAgentsInc/openagents/blob/main/books/coder/SUMMARY.md)); the [status table](README.md) gives each chapter's exact qualified scope.
Small-robot chapters 256 and 260–265, frontier-pretraining chapters 285–326, and frontier-engine/TPU/post-training/security chapters 327–334 are design drafts.
