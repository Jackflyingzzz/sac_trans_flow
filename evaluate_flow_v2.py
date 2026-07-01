"""
Evaluation script for a trained Informed-SAC (belief-state, v2) agent on the
2D cylinder flow-control environment.

Mirrors ``train_flow_immediatepush_v2.py`` exactly so that the saved weights
line up with the rebuilt networks.  The v2 stack differs from the v1 stack
(see ``evaluate_flow.py``) in two key ways:

  * The env is built with ``include_actions=True``, which appends the action
    that was just executed to every per-frame observation.  The per-frame
    layout grows from ``[probes]`` to ``[probes, action]`` (e.g. for
    ``cyl2_body72_wake128`` with 4 jets: ``[200 probes, 4 jet actions]``
    -> per_frame=204, state_dim = 204 * n_stack).

  * ``policy_net.get_action`` no longer takes a ``prev_action`` argument —
    the action information is read off the observation natively, so no
    SAC-side ``prev_action`` plumbing is needed.

Usage
-----
    python evaluate_flow_v2.py \
        --config test/cyl2_belief_state_delta/flow_config_nonlinear_v2.yml \
        --task   cyl2_y2_drag \
        --mode   informed \
        --horizon 600 \
        --model-dir   test/cyl2_belief_state_delta/model/informed \
        --vecnormalize test/cyl2_belief_state_delta/model/informed/vecnormalize.pkl \
        --data-save-path test/cyl2_belief_state_delta/data_evaluation
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecFrameStack,
    VecMonitor,
    VecNormalize,
)

# ---------------------------------------------------------------------------
# Hardcoded to match flow_env/simulation_base/env.py (resume_env), where
# ``number_steps_execution = 125`` solver substeps per env action.  This is
# the multiplier that converts ``env_step`` -> ``solver_step`` for syncing
# the latent log with the env's 0_debug.csv and the dumped VTU snapshots.
# If you ever change it in the env, update this constant too.
# ---------------------------------------------------------------------------
NUMBER_STEPS_EXECUTION = 125

# ---------------------------------------------------------------------------
# Make local packages importable (must happen BEFORE importing train_flow_*).
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FLOW_ENV_DIR = os.path.join(SCRIPT_DIR, "flow_env")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, FLOW_ENV_DIR)
sys.path.insert(0, os.path.join(FLOW_ENV_DIR, "simulation_base"))

# Reuse the exact training-side builders so the rebuilt nets line up with the
# saved weights.  This guarantees the wrapper stack, encoder shape and policy
# input dim all match what produced the v2 checkpoint.
from train_flow_immediatepush_v2 import (  # noqa: E402
    DEFAULTS,
    ObservationMaskWrapper,
    TaskConfig,
    build_trainer,
    load_config,
    make_flow_env_fn,
    merge_informed_params,
    parse_hidden_sizes,
    set_seed,
)
from common.buffers import LiveEpisodeSequenceReplayBuffer  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _compute_student_input_and_latent(feature_extractor, obs_vec, device):
    """Compute the student encoder's MLP input *and* output latent for one
    observation, mirroring ``StudentTeacherEncoder.encode_student`` exactly.

    Why both? For UMAP "before vs. after" visualisations the user wants the
    raw vector that the MLP consumes (``student_input``, shape
    ``n_stack * len(input_idxs)``) and the produced latent
    (``student_latent``, shape ``encoder_latent_dim``).

    Args:
        feature_extractor: ``StudentTeacherEncoder`` instance.
        obs_vec: 1-D numpy array of shape ``(state_dim,)`` — the (possibly
            VecNormalize-normalised, frame-stacked) observation that would
            be passed to ``policy_net.get_action``.
        device: torch device.

    Returns:
        Tuple ``(student_input, student_latent)`` of 1-D numpy arrays.
    """
    state_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
    fe = feature_extractor
    with torch.no_grad():
        # Reproduce encode_student()'s reshape + index_select + flatten.
        full_input = state_t.reshape(state_t.shape[0], fe.n_stack, -1)
        student_in = full_input[:, :, fe.input_idxs].reshape(state_t.shape[0], -1)
        # Re-use the same call path the policy/critic use, so we never
        # drift out of sync with the live encoder.
        student_z = fe.encode_student(state_t)
    return (
        student_in.cpu().numpy().reshape(-1),
        student_z.cpu().numpy().reshape(-1),
    )


def _save_encoder_logs(
    *,
    data_save_path: str,
    env_steps: list[int],
    solver_steps: list[int],
    episodes: list[int],
    student_inputs: list[np.ndarray],
    student_latents: list[np.ndarray],
    feature_extractor,
    source_tag: str,
    task_name: str,
    mode: str,
    seed: int,
    dump_vtu,
) -> None:
    """Persist the per-step student encoder input + latent to NPZ files.

    Produces two self-contained NPZ files in ``data_save_path``:

      * ``student_encoder_input.npz``  -> raw vector fed into the MLP
            (``student_input``, shape ``(N, student_in_dim)``)
      * ``student_encoder_latent.npz`` -> MLP output / latent
            (``student_latent``, shape ``(N, latent_dim)``)

    Each NPZ additionally stores ``env_step``, ``solver_step`` and
    ``episode`` so it can be joined row-by-row with the env's
    ``0_debug.csv`` (where ``solver_step`` matches the ``Step`` column).
    A ``student_encoder_meta.json`` sidecar records the encoder shape,
    ``input_idxs`` and the eval configuration for traceability.
    """
    env_step_arr = np.asarray(env_steps, dtype=np.int64)
    solver_step_arr = np.asarray(solver_steps, dtype=np.int64)
    episode_arr = np.asarray(episodes, dtype=np.int64)
    inputs_arr = np.stack(student_inputs, axis=0).astype(np.float32)
    latents_arr = np.stack(student_latents, axis=0).astype(np.float32)

    input_path = os.path.join(data_save_path, "student_encoder_input.npz")
    latent_path = os.path.join(data_save_path, "student_encoder_latent.npz")

    np.savez(
        input_path,
        env_step=env_step_arr,
        solver_step=solver_step_arr,
        episode=episode_arr,
        student_input=inputs_arr,
    )
    np.savez(
        latent_path,
        env_step=env_step_arr,
        solver_step=solver_step_arr,
        episode=episode_arr,
        student_latent=latents_arr,
    )

    # Sidecar metadata for traceability.  Keeps the NPZ files compact while
    # still letting the user reconstruct the eval configuration (e.g. which
    # obs indices the student encoder selected).
    meta = {
        "source": source_tag,
        "task": task_name,
        "mode": mode,
        "seed": int(seed),
        "n_stack": int(feature_extractor.n_stack),
        "input_idxs": feature_extractor.input_idxs.cpu().numpy().tolist(),
        "student_in_dim": int(inputs_arr.shape[1]),
        "latent_dim": int(feature_extractor.encoder_latent_dim),
        "n_steps_logged": int(inputs_arr.shape[0]),
        "number_steps_execution": int(NUMBER_STEPS_EXECUTION),
        "dump_vtu": (int(dump_vtu) if isinstance(dump_vtu, (int, np.integer))
                     and not isinstance(dump_vtu, bool) else bool(dump_vtu)),
        "note": (
            "Row k corresponds to the observation at solver_step = "
            "env_step * number_steps_execution, which matches the k-th "
            "data row in 0_debug.csv (after the header) and the k-th VTU "
            "snapshot (u.pvd / p.pvd) when dump_vtu == number_steps_execution."
        ),
    }
    meta_path = os.path.join(data_save_path, "student_encoder_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[encoder-log] student_input  ({inputs_arr.shape}) -> {input_path}")
    print(f"[encoder-log] student_latent ({latents_arr.shape}) -> {latent_path}")
    print(f"[encoder-log] meta sidecar   -> {meta_path}")

    # ---- sync check vs. 0_debug.csv ----
    debug_csv = os.path.join(data_save_path, "0_debug.csv")
    if os.path.exists(debug_csv):
        try:
            csv_solver_steps: list[int] = []
            with open(debug_csv, "r") as f:
                reader = csv.reader(f, delimiter=";")
                header = next(reader, None)
                if header is None:
                    return
                try:
                    step_col = header.index("Step")
                except ValueError:
                    return
                for r in reader:
                    if len(r) > step_col:
                        try:
                            csv_solver_steps.append(int(r[step_col]))
                        except ValueError:
                            pass
            n_csv = len(csv_solver_steps)
            n_log = int(solver_step_arr.shape[0])
            n_compare = min(n_csv, n_log)
            matched = (
                n_compare > 0
                and all(
                    int(solver_step_arr[i]) == int(csv_solver_steps[i])
                    for i in range(n_compare)
                )
            )
            print(f"[encoder-log] sync check: 0_debug.csv has {n_csv} data "
                  f"rows, encoder log has {n_log} entries; "
                  f"first {n_compare} 'Step' values "
                  f"{'MATCH' if matched else 'DO NOT MATCH'} latent solver_step.")
            if not matched and n_compare > 0:
                # Show the first mismatch to help debugging.
                for i in range(n_compare):
                    if int(solver_step_arr[i]) != int(csv_solver_steps[i]):
                        print(f"[encoder-log]   first mismatch at index {i}: "
                              f"latent solver_step={int(solver_step_arr[i])} "
                              f"vs CSV Step={csv_solver_steps[i]}")
                        break
        except Exception as exc:  # pragma: no cover (best-effort check only)
            print(f"[encoder-log] sync check skipped ({exc!r}).")


def find_task(tasks: list[dict], name: str | None) -> dict:
    if name is None:
        if len(tasks) != 1:
            raise ValueError(
                "Multiple tasks in config; use --task to pick one explicitly."
            )
        return tasks[0]
    for t in tasks:
        if t.get("name") == name:
            return t
    raise ValueError(f"Task '{name}' not found in config.")


def build_eval_env(
    task: TaskConfig,
    task_cfg: dict,
    defaults: dict,
    mode: str,
    horizon: int,
    data_save_path: str,
    seed: int,
    vecnormalize_path: str | None,
    dump_vtu: int | bool = False,
):
    """Build a *single-env* DummyVecEnv with the same wrapper stack as training.

    The CFD env opens its mesh / restart files via **relative** paths
    (``meshes/...``).  Because we use ``DummyVecEnv`` here (single env, runs
    in-process), every later ``env.reset()`` / ``env.step()`` call must also
    happen with ``cwd == flow_env``.  So we chdir into ``flow_env`` and return
    the original cwd to the caller, which is responsible for restoring it
    after ``env.close()``.
    """
    informed_params = merge_informed_params(task_cfg, defaults)
    n_stack = int(task_cfg.get("n_stack",
                               informed_params.get("n_stack",
                                                   defaults.get("n_stack", 1))))

    original_cwd = os.getcwd()
    os.chdir(FLOW_ENV_DIR)

    # NOTE: include_actions=True is the key v2 difference.  It is read from
    # the YAML config (defaults to False) and propagated into resume_env via
    # the v2-specific make_flow_env_fn signature.
    env_fn = make_flow_env_fn(
        distribution_type=task.distribution_type,
        horizon=horizon,                       # user-defined eval horizon
        second_cylinder_x=task.second_cylinder_x,
        second_cylinder_y=task.second_cylinder_y,
        save_state=task.save_state,
        data_save_path=data_save_path,         # -> data_evaluation/*_debug.csv
        seed=seed,
        n_env_idx=0,
        include_actions=task.include_actions,  # <-- v2-only kwarg
        dump_vtu=dump_vtu,                     # 0/False -> disabled; N -> dump every N solver steps
    )
    env = DummyVecEnv([env_fn])
    # NOTE: we deliberately do NOT chdir back here.  DummyVecEnv runs the env
    # in-process, so the cwd at reset()/step() time must remain flow_env for
    # the CFD solver to find its meshes/*.pkl.

    # VecMonitor writes episode summary (length, return) to monitor.csv.
    # data_save_path is resolved to an absolute path by the caller, so this is
    # cwd-independent.
    monitor_path = os.path.join(data_save_path, "eval_monitor.csv")
    env = VecMonitor(env, filename=monitor_path)

    use_vecnormalize = task_cfg.get("use_vecnormalize", defaults["use_vecnormalize"])
    if use_vecnormalize:
        if vecnormalize_path is None or not os.path.exists(vecnormalize_path):
            raise FileNotFoundError(
                f"use_vecnormalize=True in config but VecNormalize stats not "
                f"found at: {vecnormalize_path!r}"
            )
        env = VecNormalize.load(vecnormalize_path, env)
        # Freeze normalisation stats; never normalise rewards during eval.
        env.training = False
        env.norm_reward = False

    if mode == "pomdp":
        input_idxs = task_cfg.get("informed_obs_indices", None)
        if input_idxs is None:
            raise ValueError("Missing 'informed_obs_indices' for pomdp mode.")
        env = ObservationMaskWrapper(env, input_idxs)

    if mode != "normal" and n_stack > 1:
        env = VecFrameStack(env, n_stack=n_stack)

    return env, n_stack, informed_params, original_cwd


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def run_evaluation(args: argparse.Namespace) -> None:
    defaults, tasks = load_config(args.config)
    task_cfg = find_task(tasks, args.task)

    # --- TaskConfig parsing (mirrors train_flow_immediatepush_v2.run_task) ---
    task_fields = {f.name for f in TaskConfig.__dataclass_fields__.values()}
    task_kwargs = {k: task_cfg[k] for k in task_fields if k in task_cfg}
    for k in task_fields:
        if k not in task_kwargs and k in defaults:
            task_kwargs[k] = defaults[k]
    task = TaskConfig(**task_kwargs)

    # Override horizon with the user-defined eval horizon
    task.horizon = int(args.horizon)

    seed = int(args.seed if args.seed is not None
               else task_cfg.get("seed", defaults["seed"]))
    set_seed(seed)

    # ---- resolve paths ----
    config_dir = os.path.dirname(os.path.abspath(args.config))
    model_dir = args.model_dir or os.path.join(
        defaults["model_dir"], args.mode
    )
    if not os.path.isabs(model_dir):
        model_dir = os.path.abspath(model_dir)
    model_prefix = os.path.join(model_dir, "sac")

    vecnorm_path = args.vecnormalize
    if vecnorm_path is None:
        cand = os.path.join(model_dir, "vecnormalize.pkl")
        vecnorm_path = cand if os.path.exists(cand) else None
    elif not os.path.isabs(vecnorm_path):
        vecnorm_path = os.path.abspath(vecnorm_path)

    data_save_path = args.data_save_path or os.path.join(
        config_dir, "data_evaluation"
    )
    if not os.path.isabs(data_save_path):
        data_save_path = os.path.abspath(data_save_path)
    os.makedirs(data_save_path, exist_ok=True)

    # Normalise dump_vtu: any positive int N -> dump every N solver steps,
    # 0 / negative -> disabled.  number_steps_execution per env step is 125,
    # so dump_vtu=125 yields one VTU per env action (natural sampling).
    dump_vtu_int = max(0, int(args.dump_vtu)) if args.dump_vtu is not None else 0
    dump_vtu_arg = dump_vtu_int if dump_vtu_int > 0 else False

    print(f"[eval-v2] config        : {args.config}")
    print(f"[eval-v2] task          : {task.name}  mode={args.mode}")
    print(f"[eval-v2] horizon       : {task.horizon}  seed={seed}")
    print(f"[eval-v2] include_actions: {task.include_actions}")
    print(f"[eval-v2] model prefix  : {model_prefix}")
    print(f"[eval-v2] vecnormalize  : {vecnorm_path}")
    print(f"[eval-v2] data_save_path: {data_save_path}")
    print(f"[eval-v2] dump_vtu      : {dump_vtu_arg} "
          f"(0/False=disabled, N=every N solver steps; VTUs -> "
          f"{os.path.join(data_save_path, 'vtu')})")

    # ---- env ----
    # build_eval_env chdirs into flow_env and does NOT restore the cwd, because
    # the in-process DummyVecEnv needs cwd=flow_env at every reset/step.
    env, n_stack, informed_params, original_cwd = build_eval_env(
        task=task,
        task_cfg=task_cfg,
        defaults=defaults,
        mode=args.mode,
        horizon=task.horizon,
        data_save_path=data_save_path,
        seed=seed,
        vecnormalize_path=vecnorm_path,
        dump_vtu=dump_vtu_arg,
    )

    action_dim = env.action_space.shape[0]
    action_scale = float(env.action_space.high[0])
    state_dim = int(env.observation_space.shape[0])
    print(f"[eval-v2] n_stack={n_stack} state_dim={state_dim} action_dim={action_dim}")

    # ---- trainer (we only need policy_net.get_action) ----
    batch_size = int(task_cfg.get("batch_size", defaults["batch_size"]))
    multistep_horizon = int(task_cfg.get(
        "multistep_horizon",
        informed_params.get("multistep_horizon", defaults.get("multistep_horizon", 5)),
    ))
    temporal_coef = float(task_cfg.get(
        "temporal_coef",
        informed_params.get("temporal_coef", defaults.get("temporal_coef", 0.5)),
    ))
    hidden_sizes = parse_hidden_sizes(
        task_cfg.get("hidden_dim", defaults["hidden_dim"]))

    # Dummy buffer: never populated, never sampled. Just satisfies trainer ctor.
    replay_buffer = LiveEpisodeSequenceReplayBuffer(
        capacity=max(multistep_horizon * 2, 8),
        seq_len=multistep_horizon,
    )

    # NOTE: v2's build_trainer takes neither ``use_prev_action`` nor
    # ``raw_action_dim`` — the action info is now embedded in the obs.
    sac_trainer = build_trainer(
        mode=args.mode,
        replay_buffer=replay_buffer,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_sizes=hidden_sizes,
        ent_coef=task_cfg.get("ent_coef", defaults["ent_coef"]),
        target_entropy=task_cfg.get("target_entropy",
                                    defaults.get("target_entropy", "auto")),
        soft_tau=float(task_cfg.get("soft_tau", defaults["soft_tau"])),
        gamma=float(task_cfg.get("gamma", defaults["gamma"])),
        batch_size=batch_size,
        task_cfg=task_cfg,
        defaults=defaults,
        log_dir=data_save_path,
        tb_log_every=10_000_000,
        learning_rate=float(task_cfg.get("learning_rate",
                                         defaults.get("learning_rate", 1e-4))),
        critic_target_update_frequency=int(
            task_cfg.get("critic_target_update_frequency",
                         defaults.get("critic_target_update_frequency", 1))),
        multistep_horizon=multistep_horizon,
        temporal_coef=temporal_coef,
    )

    # ---- load weights ----
    print(f"[eval-v2] loading model from prefix: {model_prefix}")
    sac_trainer.load_model(model_prefix)

    # ---- decide whether to log encoder I/O ----
    # Only ``informed`` mode has a student encoder.  For ``normal``/``pomdp``
    # the trainer has no StudentTeacherEncoder and we silently skip the
    # latent dump.
    log_latents = (
        args.mode == "informed"
        and hasattr(sac_trainer, "feature_extractor")
        and sac_trainer.feature_extractor is not None
    )
    if log_latents:
        sac_trainer.feature_extractor.eval()
        student_in_dim = (
            int(sac_trainer.feature_extractor.input_idxs.numel())
            * int(sac_trainer.feature_extractor.n_stack)
        )
        latent_dim = int(sac_trainer.feature_extractor.encoder_latent_dim)
        print(f"[eval-v2] latent logging ENABLED  -> "
              f"student_input dim={student_in_dim}, latent dim={latent_dim}")
        print(f"[eval-v2] each logged row corresponds to obs at "
              f"solver_step = env_step * {NUMBER_STEPS_EXECUTION}, "
              f"matching the 'Step' column in 0_debug.csv and the VTU "
              f"snapshot index.")
    else:
        print(f"[eval-v2] latent logging DISABLED (mode={args.mode!r}; "
              f"no StudentTeacherEncoder).")

    try:
        # ---- single deterministic episode ----
        obs = env.reset()

        ep_return = 0.0
        rows: list[list[float]] = []  # mirror of debug.csv, kept in memory too

        # Buffers for encoder I/O.  Indexed by env step k = 0..horizon-1.
        # The k-th entry corresponds to the obs the agent sees BEFORE
        # executing action_k, i.e. solver_step = k * NUMBER_STEPS_EXECUTION,
        # which matches the k-th data row in 0_debug.csv (after the header)
        # and the k-th dumped VTU snapshot when --dump-vtu==NUMBER_STEPS_EXECUTION.
        env_step_log: list[int] = []
        solver_step_log: list[int] = []
        episode_log: list[int] = []
        student_input_log: list[np.ndarray] = []
        student_latent_log: list[np.ndarray] = []

        # Track the (1-indexed) env episode_number for the metadata column
        # in the encoder log.  The CFD env increments episode_number from 0
        # to 1 on the first reset(), so the value we log here matches the
        # "Episode" column written to 0_debug.csv.
        eval_episode_number = 1

        # Cache torch device once (re-resolving cuda availability per step
        # would be wasteful).  Matches the device used by load_model() in
        # the SAC trainer.
        torch_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        for step in range(task.horizon):
            # --- log encoder I/O for the current obs (BEFORE env.step) ---
            if log_latents:
                student_in_np, student_z_np = _compute_student_input_and_latent(
                    sac_trainer.feature_extractor, obs[0], device=torch_device,
                )
                env_step_log.append(step)
                solver_step_log.append(step * NUMBER_STEPS_EXECUTION)
                episode_log.append(eval_episode_number)
                student_input_log.append(student_in_np)
                student_latent_log.append(student_z_np)

            with torch.no_grad():
                # v2: no prev_action kwarg — the action is already in the obs.
                action = sac_trainer.policy_net.get_action(
                    obs[0],
                    deterministic=True,
                )
            action = np.asarray(action, dtype=np.float32).reshape(1, -1)
            env_action = action * action_scale

            next_obs, reward, done, infos = env.step(env_action)
            ep_return += float(reward[0])
            rows.append([step, float(reward[0]), float(action[0, 0])])

            obs = next_obs

            if done[0]:
                print(f"[eval-v2] episode finished at step {step + 1} "
                      f"(TimeLimit.truncated={infos[0].get('TimeLimit.truncated')})")
                break

        # Write a compact per-step rollout summary alongside the env's <n>_debug.csv
        rollout_csv = os.path.join(data_save_path, "eval_rollout.csv")
        with open(rollout_csv, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["step", "reward", "action0"])
            w.writerows(rows)

        # ---- save student encoder I/O ----
        if log_latents and len(student_latent_log) > 0:
            _save_encoder_logs(
                data_save_path=data_save_path,
                env_steps=env_step_log,
                solver_steps=solver_step_log,
                episodes=episode_log,
                student_inputs=student_input_log,
                student_latents=student_latent_log,
                feature_extractor=sac_trainer.feature_extractor,
                source_tag="evaluate_flow_v2",
                task_name=task.name,
                mode=args.mode,
                seed=seed,
                dump_vtu=dump_vtu_arg,
            )

        print(f"[eval-v2] episode return = {ep_return:.4f} over {len(rows)} steps")
        print(f"[eval-v2] rollout summary -> {rollout_csv}")
        print(f"[eval-v2] env debug CSV   -> {os.path.join(data_save_path, '0_debug.csv')}")

        env.close()
    finally:
        # Restore the caller's cwd (we chdir'd into flow_env in build_eval_env).
        os.chdir(original_cwd)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deterministic single-episode evaluation of a trained "
                    "Informed-SAC (belief-state, v2) flow-control agent."
    )
    p.add_argument("--config", required=True,
                   help="YAML config used for the training run.")
    p.add_argument("--task", default=None,
                   help="Task name in the config (omit if there's only one).")
    p.add_argument("--mode", default="informed",
                   choices=["normal", "informed", "pomdp"],
                   help="Must match the mode the checkpoint was trained with.")
    p.add_argument("--horizon", type=int, required=True,
                   help="User-defined episode length (env steps).")
    p.add_argument("--model-dir", default=None,
                   help="Directory containing sac_q1/sac_q2/sac_policy "
                        "(default: <config defaults.model_dir>/<mode>).")
    p.add_argument("--vecnormalize", default=None,
                   help="Path to vecnormalize.pkl (default: "
                        "<model-dir>/vecnormalize.pkl if present).")
    p.add_argument("--data-save-path", default=None,
                   help="Where the env writes its <n>_debug.csv "
                        "(default: <config dir>/data_evaluation).")
    p.add_argument("--seed", type=int, default=None,
                   help="Override seed (default: from config).")
    p.add_argument("--dump-vtu", type=int, default=0,
                   help="Dump a VTU snapshot of (u, p) every N solver steps "
                        "during the deterministic eval episode.  0 disables "
                        "(default).  Files are written under "
                        "<data-save-path>/vtu/<env_idx>/ep_<episode>/{u,p}.pvd. "
                        "number_steps_execution per env step is 125, so "
                        "--dump-vtu 125 yields one VTU per env action.")
    return p.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
