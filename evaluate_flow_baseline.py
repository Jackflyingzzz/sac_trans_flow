"""
No-actuation BASELINE evaluation for the 2D cylinder flow-control env.

This script mirrors ``evaluate_flow_v2.py`` (same env build, same wrapper
stack, same VecNormalize handling) but **bypasses the policy entirely** and
feeds a zero action at every step.  The CFD env therefore logs the
uncontrolled drag/lift trajectory (Jet0..JetN = 0) into its per-step CSV
(``<data_save_path>/0_debug.csv``).

Because no policy is queried, no trained checkpoint is loaded — the
``--model-dir`` flag is intentionally absent.  ``--vecnormalize`` is still
accepted (and required when ``use_vecnormalize: true`` in the YAML) so the
env wrapper stack matches the one used by the trained-agent evaluation,
keeping the per-step CSV format identical between the two runs.

Usage
-----
    python evaluate_flow_baseline.py \
        --config test/cyl2_belief_state_delta/flow_config_nonlinear_v2.yml \
        --task   cyl2_y2_drag \
        --mode   informed \
        --horizon 900 \
        --vecnormalize test/cyl2_belief_state_delta/model/informed/vecnormalize.pkl \
        --data-save-path test/cyl2_belief_state_delta/data_evaluation_baseline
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
# ``number_steps_execution = 125`` solver substeps per env action.  Used to
# convert ``env_step`` -> ``solver_step`` so the latent log lines up with
# the env's 0_debug.csv ("Step" column) and the VTU snapshot index.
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

# Reuse the v2 training-side builders to guarantee the env / wrapper stack
# matches the trained-agent eval byte-for-byte (so the resulting *_debug.csv
# columns line up across runs).
from train_flow_immediatepush_v2 import (  # noqa: E402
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
# helpers (shared in spirit with evaluate_flow_v2.py)
# ---------------------------------------------------------------------------

def _compute_student_input_and_latent(feature_extractor, obs_vec, device):
    """See ``evaluate_flow_v2._compute_student_input_and_latent``.

    Duplicated here so the baseline script stays a single self-contained
    file (eval scripts have no shared utils module today).
    """
    state_t = torch.as_tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
    fe = feature_extractor
    with torch.no_grad():
        full_input = state_t.reshape(state_t.shape[0], fe.n_stack, -1)
        student_in = full_input[:, :, fe.input_idxs].reshape(state_t.shape[0], -1)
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
    """Persist per-step encoder I/O to NPZ + a JSON sidecar.

    Output layout (under ``data_save_path``):

      * ``student_encoder_input.npz``   keys: env_step, solver_step,
            episode, student_input  -> shape (N, student_in_dim)
      * ``student_encoder_latent.npz``  keys: env_step, solver_step,
            episode, student_latent -> shape (N, latent_dim)
      * ``student_encoder_meta.json``   eval config + encoder shape for
            traceability.

    Row k corresponds to the obs at ``solver_step = k * NUMBER_STEPS_EXECUTION``,
    which matches the k-th data row in ``0_debug.csv`` and the k-th VTU
    snapshot (when ``dump_vtu == NUMBER_STEPS_EXECUTION``).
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
                for i in range(n_compare):
                    if int(solver_step_arr[i]) != int(csv_solver_steps[i]):
                        print(f"[encoder-log]   first mismatch at index {i}: "
                              f"latent solver_step={int(solver_step_arr[i])} "
                              f"vs CSV Step={csv_solver_steps[i]}")
                        break
        except Exception as exc:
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
    """Build a single-env DummyVecEnv with the same wrapper stack as v2 eval.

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

    env_fn = make_flow_env_fn(
        distribution_type=task.distribution_type,
        horizon=horizon,                       # user-defined eval horizon
        second_cylinder_x=task.second_cylinder_x,
        second_cylinder_y=task.second_cylinder_y,
        save_state=task.save_state,
        data_save_path=data_save_path,         # -> data_evaluation_*/<n>_debug.csv
        seed=seed,
        n_env_idx=0,
        include_actions=task.include_actions,  # v2-only kwarg
        dump_vtu=dump_vtu,                     # 0/False -> disabled; N -> dump every N solver steps
    )
    env = DummyVecEnv([env_fn])
    # NOTE: do NOT chdir back here; DummyVecEnv runs the env in-process and
    # the CFD solver still needs cwd=flow_env at every reset()/step().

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

    vecnorm_path = args.vecnormalize
    if vecnorm_path is not None and not os.path.isabs(vecnorm_path):
        vecnorm_path = os.path.abspath(vecnorm_path)

    # Optional: model dir holding the trained encoder weights.  Only used to
    # build / load the student encoder so we can log its input + latent on
    # the uncontrolled (zero-action) trajectory.  The policy is still NOT
    # used at any point — actions remain zero.
    model_dir = args.model_dir
    if model_dir is not None and not os.path.isabs(model_dir):
        model_dir = os.path.abspath(model_dir)
    model_prefix = os.path.join(model_dir, "sac") if model_dir is not None else None

    data_save_path = args.data_save_path or os.path.join(
        config_dir, "data_evaluation_baseline"
    )
    if not os.path.isabs(data_save_path):
        data_save_path = os.path.abspath(data_save_path)
    os.makedirs(data_save_path, exist_ok=True)

    # Normalise dump_vtu: any positive int N -> dump every N solver steps,
    # 0 / negative -> disabled.  number_steps_execution per env step is 125,
    # so dump_vtu=125 yields one VTU per env action (natural sampling).
    dump_vtu_int = max(0, int(args.dump_vtu)) if args.dump_vtu is not None else 0
    dump_vtu_arg = dump_vtu_int if dump_vtu_int > 0 else False

    print(f"[eval-baseline] config        : {args.config}")
    print(f"[eval-baseline] task          : {task.name}  mode={args.mode}")
    print(f"[eval-baseline] horizon       : {task.horizon}  seed={seed}")
    print(f"[eval-baseline] include_actions: {task.include_actions}")
    print(f"[eval-baseline] vecnormalize  : {vecnorm_path}")
    print(f"[eval-baseline] model_dir     : {model_dir} "
          f"({'encoder logging ENABLED' if model_dir else 'encoder logging DISABLED'})")
    print(f"[eval-baseline] data_save_path: {data_save_path}")
    print(f"[eval-baseline] dump_vtu      : {dump_vtu_arg} "
          f"(0/False=disabled, N=every N solver steps; VTUs -> "
          f"{os.path.join(data_save_path, 'vtu')})")
    print(f"[eval-baseline] policy        : DISABLED (zero-action baseline)")

    # ---- env ----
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
    print(f"[eval-baseline] n_stack={n_stack} state_dim={state_dim} action_dim={action_dim}")

    # ---- optional: build trainer + load encoder weights ----
    # We only need ``feature_extractor`` from the trainer, not the policy or
    # critics — but the cleanest way to get a correctly-shaped encoder is to
    # run the same build_trainer() that evaluate_flow_v2.py uses and then
    # call load_model().  load_model() also loads the Q nets and policy; we
    # simply never query them, so the zero-action baseline is preserved.
    sac_trainer = None
    log_latents = False
    if (
        model_prefix is not None
        and args.mode == "informed"
    ):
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

        replay_buffer = LiveEpisodeSequenceReplayBuffer(
            capacity=max(multistep_horizon * 2, 8),
            seq_len=multistep_horizon,
        )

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
        print(f"[eval-baseline] loading encoder weights from prefix: {model_prefix}")
        sac_trainer.load_model(model_prefix)

        if hasattr(sac_trainer, "feature_extractor") and sac_trainer.feature_extractor is not None:
            sac_trainer.feature_extractor.eval()
            log_latents = True
            student_in_dim = (
                int(sac_trainer.feature_extractor.input_idxs.numel())
                * int(sac_trainer.feature_extractor.n_stack)
            )
            latent_dim = int(sac_trainer.feature_extractor.encoder_latent_dim)
            print(f"[eval-baseline] latent logging ENABLED  -> "
                  f"student_input dim={student_in_dim}, latent dim={latent_dim}")
            print(f"[eval-baseline] each logged row corresponds to obs at "
                  f"solver_step = env_step * {NUMBER_STEPS_EXECUTION}, "
                  f"matching the 'Step' column in 0_debug.csv and the VTU "
                  f"snapshot index.")
        else:
            print(f"[eval-baseline] WARNING: trainer has no feature_extractor; "
                  f"latent logging will be skipped.")
    elif model_prefix is not None:
        print(f"[eval-baseline] WARNING: --model-dir given but mode={args.mode!r} "
              f"has no student encoder; latent logging will be skipped.")

    try:
        # ---- single episode, zero action at every step ----
        # NOTE: previously we discarded the obs from env.reset() and from
        # env.step().  To log encoder I/O we now keep the current obs around
        # so it can be passed through encode_student() BEFORE the next
        # env.step() advances the solver.  The action stream is still zero.
        obs = env.reset()

        ep_return = 0.0
        rows: list[list[float]] = []  # mirror of debug.csv, kept in memory too

        # Pre-build the constant zero action used at every step.  Shape
        # (1, action_dim) matches the DummyVecEnv batch dim.  Multiplying by
        # action_scale is a no-op for zeros but keeps the line symmetric with
        # evaluate_flow_v2.py for easy diffing.
        zero_action = np.zeros((1, action_dim), dtype=np.float32)
        env_action = zero_action * action_scale

        # Buffers for encoder I/O.  See evaluate_flow_v2.py for the sync
        # contract: row k <-> obs at solver_step = k * NUMBER_STEPS_EXECUTION
        # <-> k-th data row in 0_debug.csv <-> k-th dumped VTU snapshot.
        env_step_log: list[int] = []
        solver_step_log: list[int] = []
        episode_log: list[int] = []
        student_input_log: list[np.ndarray] = []
        student_latent_log: list[np.ndarray] = []
        eval_episode_number = 1  # CFD env starts logging at episode_number=1

        torch_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        for step in range(task.horizon):
            # --- log encoder I/O for current obs (BEFORE env.step) ---
            if log_latents and sac_trainer is not None:
                student_in_np, student_z_np = _compute_student_input_and_latent(
                    sac_trainer.feature_extractor, obs[0], device=torch_device,
                )
                env_step_log.append(step)
                solver_step_log.append(step * NUMBER_STEPS_EXECUTION)
                episode_log.append(eval_episode_number)
                student_input_log.append(student_in_np)
                student_latent_log.append(student_z_np)

            next_obs, reward, done, infos = env.step(env_action)
            ep_return += float(reward[0])
            rows.append([step, float(reward[0]), float(zero_action[0, 0])])

            obs = next_obs

            if done[0]:
                print(f"[eval-baseline] episode finished at step {step + 1} "
                      f"(TimeLimit.truncated={infos[0].get('TimeLimit.truncated')})")
                break

        # Write a compact per-step rollout summary alongside the env's <n>_debug.csv
        rollout_csv = os.path.join(data_save_path, "eval_rollout.csv")
        with open(rollout_csv, "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["step", "reward", "action0"])
            w.writerows(rows)

        # ---- save student encoder I/O ----
        if (
            log_latents
            and sac_trainer is not None
            and len(student_latent_log) > 0
        ):
            _save_encoder_logs(
                data_save_path=data_save_path,
                env_steps=env_step_log,
                solver_steps=solver_step_log,
                episodes=episode_log,
                student_inputs=student_input_log,
                student_latents=student_latent_log,
                feature_extractor=sac_trainer.feature_extractor,
                source_tag="evaluate_flow_baseline",
                task_name=task.name,
                mode=args.mode,
                seed=seed,
                dump_vtu=dump_vtu_arg,
            )

        print(f"[eval-baseline] episode return = {ep_return:.4f} over {len(rows)} steps")
        print(f"[eval-baseline] rollout summary -> {rollout_csv}")
        print(f"[eval-baseline] env debug CSV   -> {os.path.join(data_save_path, '0_debug.csv')}")

        env.close()
    finally:
        # Restore the caller's cwd (we chdir'd into flow_env in build_eval_env).
        os.chdir(original_cwd)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="No-actuation BASELINE evaluation: same env / wrapper "
                    "stack as evaluate_flow_v2.py, but the policy is bypassed "
                    "and a zero action is fed at every step."
    )
    p.add_argument("--config", required=True,
                   help="YAML config used for the training run.")
    p.add_argument("--task", default=None,
                   help="Task name in the config (omit if there's only one).")
    p.add_argument("--mode", default="informed",
                   choices=["normal", "informed", "pomdp"],
                   help="Only affects the env wrapper stack (no policy is "
                        "loaded in baseline mode).")
    p.add_argument("--horizon", type=int, required=True,
                   help="User-defined episode length (env steps).")
    p.add_argument("--model-dir", default=None,
                   help="Directory containing sac_q1/sac_q2/sac_policy from "
                        "the matching trained run.  When provided AND "
                        "mode=informed, the student encoder weights are "
                        "loaded so that its (input, latent) is logged at "
                        "every env step into student_encoder_input.npz / "
                        "student_encoder_latent.npz.  The policy itself is "
                        "still never queried — the action stream stays "
                        "zero, so the env's 0_debug.csv records the "
                        "uncontrolled trajectory.")
    p.add_argument("--vecnormalize", default=None,
                   help="Path to vecnormalize.pkl from the matching trained "
                        "run.  Required when use_vecnormalize: true in the "
                        "YAML so the wrapper stack matches evaluate_flow_v2.py.")
    p.add_argument("--data-save-path", default=None,
                   help="Where the env writes its <n>_debug.csv "
                        "(default: <config dir>/data_evaluation_baseline).")
    p.add_argument("--seed", type=int, default=None,
                   help="Override seed (default: from config).")
    p.add_argument("--dump-vtu", type=int, default=0,
                   help="Dump a VTU snapshot of (u, p) every N solver steps "
                        "during the zero-action baseline episode.  0 "
                        "disables (default).  Files are written under "
                        "<data-save-path>/vtu/<env_idx>/ep_<episode>/{u,p}.pvd. "
                        "number_steps_execution per env step is 125, so "
                        "--dump-vtu 125 yields one VTU per env action.")
    return p.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
