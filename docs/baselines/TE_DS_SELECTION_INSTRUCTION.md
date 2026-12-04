# Final teacher experiment: bounded E checkpoint-selection comparison

Declared 4 December 2026, before full GPU execution. This is the **last planned teacher experiment before the supervisor presentation**. Student supervision, KD, new datasets and architecture changes follow after that presentation. See the [teacher report](teacher-review/TEACHER_F_E_REPORT.md) and [literature comparison](teacher-review/LITERATURE_COMPARISON.md).

## Question and fixed scope

Does selecting E by the recognition objective choose a more useful development checkpoint than teacher-forced token CE? The [frozen diagnosis](TE_DS_MIXTURE_UNKNOWN_DIAGNOSTIC.md) established incorrect initial X predictions and premature EOS; lower CE alone has not tracked free-running recognition. This comparison tests **checkpoint selection**, not a remedy for every observed learning weakness.

The [plan](../../configs/baselines/ted-selection.json) binds the LF-normalized SHA-256 of the unchanged [B2 recipe](../../configs/baselines/mixture.json). Execute **one fresh TE-DS mixture-B trajectory**, seed 20261119:

- Same unknown-289 full model, native features, train/validation roles, X/OOV targets and strict greedy inference.
- GuitarSet + SWD; exactly 16 examples from each corpus per global batch of 32, microbatch four.
- Same Adam/CE objective, LR 1e-5 through update 900, 5e-6 through 1,350, then 2.5e-6.
- Exactly **1,800 optimizer updates**, no early stopping or adaptive cap extension.
- Evaluate every 100 updates: **18 shared observation points**. CE uses all 100/64 encodable validation targets; recognition uses all 100/66 validation audio crops and raw references.
- Control: earliest strict minimum of the equal-corpus mean token CE.
- Candidate: earliest strict maximum of the equal-corpus mean free-running Tetrads. Each corpus has half the weight, irrespective of its duration.
- Retain CE-selected, recognition-selected and terminal checkpoints, their full predictions and all observation metrics. No F training, 2B arm, LR sweep, extra seed, augmentation or teacher routing.

Both selectors read the same weights at the same updates. Recognition observations preserve training RNG, model state and mode through the existing observation context. They do not send gradients or reference labels/boundaries into decoding. This paired design does not require training two separate optimization trajectories. Historical B2 CE results remain context; they are not substituted for the newly measured within-trajectory control.

## Interpretation fixed before results

Because the candidate maximizes the very development metric being displayed over the same checkpoint grid, its equal-corpus development Tetrads **cannot be lower** than the control's score, apart from a verification failure. An observed increase is not independent evidence of better generalization. The informative outputs are the magnitude, selected update/state, each corpus's gain or regression, segmentation, X coverage, per-quality behavior, and added observation cost. A zero change or selection of the same state is a valid outcome.

Report all endpoints. Keep the original B3 diagnostic pair unchanged; a new recognition-selected E receives a distinct run identity. After verification, use the declared recognition criterion to identify this run's working E checkpoint, without selecting different teachers per corpus or choosing a new criterion afterward. It remains a development candidate, not a qualified rare-chord pseudo-label generator. No additional teacher sweep follows automatically before the presentation, regardless of outcome.

## Kaggle execution

Import [b10_ted_checkpoint_selection.ipynb](../../notebooks/baselines/b10_ted_checkpoint_selection.ipynb) into a **new Kaggle draft**, enable Internet and select a GPU. Run cells in order:

1. Setup installs the editable package, explicitly activates source imports in the current kernel, prints versions/revision and runs tests. The notebook verifies the pinned external author checkout.
2. Prepare/validate the existing four B2 caches. Frame caches are required by the shared admission/identity path; only native E features enter this experiment. Data, source, runtime or cache mismatches require investigation/fresh paths, not silent overwrite.
3. CPU smoke: full topology, two updates, global batch four/microbatch two, eight-token decode budget. It exercises both criteria and endpoint reloads; its scores and forced short stops are not accuracy evidence.
4. Isolated CUDA profile: one full global-32 optimizer step and complete 100/66-crop free-running evaluation. Inspect time and peak memory before running the next cell. A random model can emit short sequences, so this profile is not a reliable upper bound on trained-model runtime.
5. Full training: one 1,800-update trajectory with all 18 CE/recognition observations. Fresh initialization must match the profile's pre-update hash. Profiling weights are not reused. Added autoregressive evaluation can be expensive; there is no established full-run duration guarantee.
6. Verify/export, then download **b3-ted-selection-seed20261119-results.zip** into local `runs/imports/`. Preserve the executed notebook version and negative results.

The ZIP includes four sealed stages (CPU profile/train, full profile/train), checkpoint states, histories, every observation timeline, endpoint metrics and data/config/split snapshots. Audio, input features and external author source are excluded. Completed identical stages can be verified/reused; changed or interrupted stages require a fresh `RUN_TAG`. There is no partial optimizer resume. Old notebooks remain historical conditions and need not be rerun.

The [selection module](../../src/acr/experiments/baselines/ted_selection.py) reuses the [B2 training loop](../../src/acr/experiments/baselines/mixture.py), input adapter, optimizer, scorer and protected observation context. Its optional hook is restricted to E/mixture and leaves the default B2 behavior intact.

## Local proof and pending work

Before sharing the notebook, exercise its actual cache-preparation and CPU-smoke cells using existing local archives, check real endpoint reloads, verify strict-best/earliest-tie decisions and compare a small optimizer trajectory with/without the extra observation hook. Check notebook imports/code cells/config/documentation links and the full project tests. Save the resulting setup evidence under `reports/baselines/ted-selection/`.

Local setup is verified: **159 project tests pass**, including four focused selection/export tests. Actual notebook cells 4/6 prepare/validate the caches and run the full-topology CPU smoke with both endpoint reloads. The tiny-optimizer regression shows identical histories/terminal weights with and without extra RNG-consuming recognition observations. Static checks cover 27 notebooks and 36 configs. [Exact setup/source evidence](../../reports/baselines/ted-selection/setup-verification.json) retains the limitations; smoke scores are not full training performance.

At protocol declaration, the full CUDA trajectory, recognition-selected E result and literature-relative empirical conclusion remain pending. After the returned ZIP is independently verified, fill the presentation result row and freeze the teacher snapshot. Then present architectures, algorithms, datasets, metrics, controlled outcomes, literature differences and unresolved limits; begin student supervision after that review.
