"""Step 4: shared Stable-Baselines3 PPO builder / trainer foundation.

This module is **shared** infrastructure: every later runner (local debug,
cloud smoke, cloud final) imports the same builder/trainer and only changes
config values. It is deliberately small.

What this module *does* provide:

- :func:`build_ppo_model` -- create an SB3 :class:`stable_baselines3.PPO`
  model from a fully wired :class:`src.rl.ppo_config.PPOConfig` and an
  already-constructed env (single Gymnasium env or SB3 ``VecEnv``).
- :class:`PPOTrainer` -- thin object holding ``(config, env, model)`` with
  ``build_model``, ``learn``, ``save``, and class-method ``load`` helpers.
- :func:`validate_ppo_env_spaces` -- assert the env exposes the stacked
  672-D observation and 2-D continuous action expected by the PPO config.
- :func:`apply_conservative_initial_policy_bias` -- intentional Step-6
  placeholder; returns the model unchanged.
- :func:`load_ppo_model` -- thin ``PPO.load`` wrapper with the same
  ``device`` / ``tensorboard_log`` defaults.

What it deliberately does NOT do:

- frame stacking / vec-env construction (Steps 1, 2),
- action / safety logging (Step 3),
- checkpoint scheduling, validation/eval callbacks, best-model selection,
- emergency-stop callbacks,
- any actual training (no ``learn`` calls happen here),
- run scripts (local-100k, cloud-smoke, cloud-final).

SB3 / PyTorch are **lazy-imported** so the rest of ``src.rl`` stays usable
in environments where they are not installed.
"""
from __future__ import annotations

import io
import json
import logging
import math
import sys
import types
from contextlib import contextmanager
from contextlib import redirect_stdout
from importlib import import_module
from pathlib import Path
from typing import Any, List, Mapping, Optional, Tuple, Union

from src.rl.ppo_config import (
    LOCKED_BATCH_SIZE,
    LOCKED_EXPECTED_CLIP_RANGE,
    LOCKED_EXPECTED_LEARNING_RATE,
    LOCKED_EXPECTED_LOG_STD_INIT,
    LOCKED_EXPECTED_N_EPOCHS,
    LOCKED_EXPECTED_TARGET_KL,
    PPOConfig,
    validate_ppo_config,
)

__all__ = [
    "PPOTrainer",
    "apply_conservative_initial_policy_bias",
    "build_ppo_model",
    "build_ppo_policy_kwargs",
    "inspect_initial_policy_action",
    "load_ppo_model",
    "print_ppo_resolved_config_block",
    "sync_sb3_ppo_training_hyperparams_from_config",
    "validate_ppo_config",
    "validate_ppo_env_spaces",
]

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Lazy SB3 / Gymnasium imports so this module can be imported even when SB3 is
# not installed (e.g. simulator-only checkouts).
# -----------------------------------------------------------------------------


def _import_sb3_ppo() -> Any:
    try:
        return import_module("stable_baselines3").PPO
    except ImportError as exc:  # pragma: no cover - hit only without SB3 installed
        raise ImportError(
            "stable-baselines3 is required to build the PPO model. "
            "Install with `pip install stable-baselines3` (already listed in "
            "requirements.txt)."
        ) from exc


def _import_gym_spaces() -> Any:
    try:
        return import_module("gymnasium").spaces
    except ImportError as exc:  # pragma: no cover - guarded
        raise ImportError(
            "gymnasium is required by src.rl.ppo_trainer. "
            "Install with `pip install gymnasium`."
        ) from exc


# -----------------------------------------------------------------------------
# Env space validation
# -----------------------------------------------------------------------------


def _resolve_env_spaces(env: Any) -> Tuple[Any, Any]:
    """Return ``(observation_space, action_space)`` for either a Gymnasium env
    or an SB3 ``VecEnv``. Falls back to direct attribute access otherwise."""
    obs_space = getattr(env, "observation_space", None)
    act_space = getattr(env, "action_space", None)
    if obs_space is None or act_space is None:
        raise ValueError(
            "Environment passed to the PPO trainer is missing observation_space "
            "or action_space; expected a Gymnasium env or an SB3 VecEnv."
        )
    return obs_space, act_space


def validate_ppo_env_spaces(env: Any, config: PPOConfig) -> None:
    """Validate that ``env`` exposes the stacked obs / 2-D action spaces.

    Checks
    ------
    - ``observation_space`` is a 1-D ``gym.spaces.Box`` of shape
      ``(config.observation.stacked_obs_dim,)`` -- typically ``(672,)``.
    - ``action_space`` is a ``gym.spaces.Box`` of shape ``(2,)``.
    - Action bounds match the basal-multiplier and micro-bolus ranges from
      :class:`src.rl.ppo_config.PPOActionConfig` (default basal in ``[0, 1.5]``,
      micro-bolus in ``[0, 0.20]``).

    Raises a single clear :class:`ValueError` on the first failure.
    """
    spaces = _import_gym_spaces()
    obs_space, act_space = _resolve_env_spaces(env)

    if not isinstance(obs_space, spaces.Box):
        raise ValueError(
            "PPO env must expose a gym.spaces.Box observation_space "
            f"(got {type(obs_space).__name__}). PPO is configured for the "
            "stacked 672-D observation produced by FlatFrameStackWrapper."
        )
    obs_shape = tuple(obs_space.shape or ())
    expected_obs_shape = (int(config.observation.stacked_obs_dim),)
    if obs_shape != expected_obs_shape:
        raise ValueError(
            "PPO env observation_space shape is "
            f"{obs_shape}; expected {expected_obs_shape} "
            f"(frame_stack_length={config.observation.frame_stack_length} "
            f"× base_obs_dim={config.observation.base_obs_dim}). Wrap the base "
            "env with src.rl.frame_stack.FlatFrameStackWrapper before passing "
            "it to the PPO trainer."
        )

    if not isinstance(act_space, spaces.Box):
        raise ValueError(
            "PPO env must expose a gym.spaces.Box action_space "
            f"(got {type(act_space).__name__})."
        )
    act_shape = tuple(act_space.shape or ())
    if act_shape != (int(config.action.action_dim),):
        raise ValueError(
            "PPO env action_space shape is "
            f"{act_shape}; expected ({config.action.action_dim},) "
            "[basal_multiplier, micro_bolus_u]."
        )

    import numpy as np

    low = np.asarray(act_space.low, dtype=np.float64).reshape(-1)
    high = np.asarray(act_space.high, dtype=np.float64).reshape(-1)
    expected_low = np.array(
        [config.action.basal_multiplier_low, config.action.micro_bolus_low],
        dtype=np.float64,
    )
    expected_high = np.array(
        [config.action.basal_multiplier_high, config.action.micro_bolus_high],
        dtype=np.float64,
    )
    if not np.allclose(low, expected_low, atol=1e-6) or not np.allclose(
        high, expected_high, atol=1e-6
    ):
        raise ValueError(
            "PPO env action bounds mismatch: got "
            f"low={low.tolist()}, high={high.tolist()}; expected "
            f"low={expected_low.tolist()}, high={expected_high.tolist()} "
            "(basal_multiplier ∈ [0, 1.5], micro_bolus_u ∈ [0, 0.20])."
        )


def _ppo_schedule_repr(model: Any, attr: str, *, default_remain: float = 1.0) -> str:
    """Format SB3 schedules or floats for the hyperparameter banner."""
    raw = getattr(model, attr, None)
    if raw is None:
        return repr(None)
    if callable(raw):
        try:
            rem = float(
                getattr(model, "_current_progress_remaining", default_remain)
            )
            val = raw(rem)
        except Exception:  # pragma: no cover - defensive display
            return repr(raw)
        try:
            return str(float(val))
        except Exception:
            return repr(val)
    try:
        return str(float(raw))
    except Exception:
        return repr(raw)


def print_active_ppo_hyperparameter_banner(model: Any, config: PPOConfig) -> None:
    """Stdout banner summarising SB3 knobs (single canonical layout)."""
    pk_src = getattr(model, "policy_kwargs", None)
    if not isinstance(pk_src, dict):
        pk_src = dict(build_ppo_policy_kwargs(config))
    print_ppo_resolved_config_block(model, config, policy_kwargs_source=dict(pk_src))


def _extract_policy_log_std_action_std(model: Any) -> Tuple[Optional[float], Optional[float]]:
    policy = getattr(model, "policy", None)
    if policy is None:
        return None, None
    log_std = getattr(policy, "log_std", None)
    if log_std is None:
        return None, None
    try:
        torch = import_module("torch")
    except ImportError:  # pragma: no cover
        return None, None
    t = log_std.detach().float().cpu().reshape(-1)
    log_mean = float(t.mean().item())
    std_mean = float(torch.exp(t).mean().item())
    return log_mean, std_mean


@contextmanager
def swap_ppo_train_for_stable_pickling(model: Any):
    """Temporarily restore SB3 ``PPO.train`` so ``model.save`` can cloudpickle.

    Custom ``MethodType`` train wrappers confuse SB3/cloudpickle and can drag
    in non-pickleable bookkeeping; reverting for the duration of ``save``
    keeps checkpoints identical to stock SB3 behaviour.
    """
    if not getattr(model, "_insulin_post_train_diag_attached", False):
        yield
        return

    SB3PPO = _import_sb3_ppo()
    wrapped = model.train
    model.train = SB3PPO.train.__get__(model, SB3PPO)  # type: ignore[method-assign]
    try:
        yield
    finally:
        model.train = wrapped  # type: ignore[method-assign]


def _insulin_sb3_ppo_train_with_post_diagnostics(self: Any) -> None:
    """Module-level train replacement (pickle-friendly) for PPO diagnostics."""
    SB3PPO = _import_sb3_ppo()

    buf = io.StringIO()
    with redirect_stdout(buf):
        SB3PPO.train(self)
    captured = buf.getvalue()
    if captured:
        sys.stdout.write(captured)
        sys.stdout.flush()

    n_kl = captured.count("Early stopping at step")
    if n_kl:
        self._insulin_kl_early_stop_warnings_total += int(n_kl)  # type: ignore[attr-defined]

    logger_sb3 = getattr(self, "logger", None)
    ntv: dict[str, Any] = (
        dict(getattr(logger_sb3, "name_to_value", {}) or {})
        if logger_sb3 is not None
        else {}
    )

    from src.rl.rollout_diagnostics import aggregate_vec_rollout_diag_flush

    rollout = aggregate_vec_rollout_diag_flush(self.get_env())

    if logger_sb3 is not None:
        train_map = (
            ("approx_kl", "train/approx_kl"),
            ("clip_fraction", "train/clip_fraction"),
            ("entropy_loss", "train/entropy_loss"),
            ("policy_gradient_loss", "train/policy_gradient_loss"),
            ("value_loss", "train/value_loss"),
            ("explained_variance", "train/explained_variance"),
        )
        for short, src in train_map:
            raw_v = ntv.get(src)
            if raw_v is None:
                continue
            try:
                fv = float(raw_v)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fv):
                continue
            logger_sb3.record(f"ppo_diag/{short}", fv)

        plm, psm = _extract_policy_log_std_action_std(self)
        if plm is not None and math.isfinite(plm):
            logger_sb3.record("ppo_diag/policy_log_std_mean", plm)
        if psm is not None and math.isfinite(psm):
            logger_sb3.record("ppo_diag/policy_action_std_mean", psm)

        for k_roll, v_roll in rollout.items():
            try:
                fv = float(v_roll)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fv):
                continue
            logger_sb3.record(f"ppo_diag/{k_roll}", fv)

        logger_sb3.record(
            "ppo_diag/kl_early_stop_events_this_update", float(int(n_kl))
        )

    log_mean_ls, mean_std = _extract_policy_log_std_action_std(self)
    ak = ntv.get("train/approx_kl")
    cf = ntv.get("train/clip_fraction")
    eh = ntv.get("train/entropy_loss")
    pg = ntv.get("train/policy_gradient_loss")
    vl = ntv.get("train/value_loss")
    ev = ntv.get("train/explained_variance")

    def _flt(x: Any) -> str:
        if x is None:
            return "na"
        try:
            v = float(x)
        except (TypeError, ValueError):
            return "na"
        if not math.isfinite(v):
            return "na"
        return f"{v:.6g}"

    shield = rollout.get(
        "rollout_shield_intervention_rate", rollout.get("shield_intervention_rate")
    )

    terminal_bits = (
        f"steps={int(getattr(self, 'num_timesteps', 0))}",
        f"approx_kl={_flt(ak)}",
        f"clip_fraction={_flt(cf)}",
        f"entropy_loss={_flt(eh)}",
        f"policy_gradient_loss={_flt(pg)}",
        f"value_loss={_flt(vl)}",
        f"explained_variance={_flt(ev)}",
        f"log_std_mean={'na' if log_mean_ls is None else _flt(log_mean_ls)}",
        f"policy_action_std_mean={'na' if mean_std is None else _flt(mean_std)}",
        f"raw_action_mean_basal={_flt(rollout.get('rollout_raw_mean_basal'))}",
        f"raw_action_std_basal={_flt(rollout.get('rollout_raw_std_basal'))}",
        f"raw_action_mean_bolus={_flt(rollout.get('rollout_raw_mean_bolus'))}",
        f"raw_action_std_bolus={_flt(rollout.get('rollout_raw_std_bolus'))}",
        f"safe_action_mean_basal={_flt(rollout.get('rollout_safe_mean_basal'))}",
        f"safe_action_std_basal={_flt(rollout.get('rollout_safe_std_basal'))}",
        f"safe_action_mean_bolus={_flt(rollout.get('rollout_safe_mean_bolus'))}",
        f"safe_action_std_bolus={_flt(rollout.get('rollout_safe_std_bolus'))}",
        f"safety_shield_intervention_rate={_flt(shield)}",
        f"kl_early_stops_this_update={int(n_kl)}",
        f"kl_early_stops_running_total="
        f"{int(getattr(self, '_insulin_kl_early_stop_warnings_total', 0))}",
    )
    print("[PPO_DIAG] " + " ".join(terminal_bits), flush=True)


def attach_ppo_post_train_diagnostics(model: Any, _config: PPOConfig) -> None:
    """Wrap ``model.train``: stdout replay, KL warning counting, TB + terminal logs."""
    if getattr(model, "_insulin_post_train_diag_attached", False):
        return

    setattr(model, "_insulin_post_train_diag_attached", True)
    setattr(model, "_insulin_kl_early_stop_warnings_total", 0)

    model.train = types.MethodType(  # type: ignore[method-assign]
        _insulin_sb3_ppo_train_with_post_diagnostics,
        model,
    )
# -----------------------------------------------------------------------------
# Builder
# -----------------------------------------------------------------------------


def build_ppo_policy_kwargs(config: PPOConfig) -> dict:
    """Build the ``policy_kwargs`` dict for SB3 ``MlpPolicy`` from the config.

    Uses ``config.architecture.policy_net_arch`` for ``pi`` and
    ``config.architecture.value_net_arch`` for ``vf``. Default is
    ``[512, 512]`` for both, kept identical for local-debug and cloud runs.

    Also forwards ``config.initial_policy.initial_log_std`` to SB3 as
    ``log_std_init`` so the actor's diagonal Gaussian distribution starts
    with a moderate exploration radius (default ``-2.0``). PPO is
    free to update both the mean and ``log_std`` during training; this only
    sets the *initial* value.
    """
    pi_arch: List[int] = [int(x) for x in config.architecture.policy_net_arch]
    vf_arch: List[int] = [int(x) for x in config.architecture.value_net_arch]
    if not pi_arch or not vf_arch:
        raise ValueError(
            "policy_net_arch and value_net_arch must each have >=1 hidden layer; "
            f"got pi={pi_arch}, vf={vf_arch}."
        )
    return {
        "net_arch": {"pi": pi_arch, "vf": vf_arch},
        "log_std_init": float(config.initial_policy.initial_log_std),
    }


def _ppo_attr_numeric(model: Any, attr: str) -> Optional[float]:
    """Interpret SB3 floats or scalar schedules at ``_current_progress_remaining``."""
    raw = getattr(model, attr, None)
    if raw is None:
        return None
    if callable(raw):
        try:
            rem = float(getattr(model, "_current_progress_remaining", 1.0))
            val = raw(rem)
        except Exception:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def snapshot_sb3_ppo_training_hyperparams(model: Any) -> dict[str, Any]:
    lr = _ppo_attr_numeric(model, "learning_rate")
    cr = _ppo_attr_numeric(model, "clip_range")
    tk = getattr(model, "target_kl", None)
    try:
        tkf = float(tk) if tk is not None else None
    except (TypeError, ValueError):
        tkf = None
    snap: dict[str, Any] = {"learning_rate": lr, "clip_range": cr, "target_kl": tkf}
    for attr, key in (
        ("n_steps", "n_steps"),
        ("batch_size", "batch_size"),
        ("n_epochs", "n_epochs"),
    ):
        try:
            snap[key] = int(getattr(model, attr))
        except Exception:
            snap[key] = None
    for attr in ("gamma", "gae_lambda", "ent_coef", "vf_coef", "max_grad_norm"):
        snap[attr] = _ppo_attr_numeric(model, attr)
    return snap


def sync_sb3_ppo_training_hyperparams_from_config(model: Any, config: PPOConfig) -> None:
    """Align SB3 PPO knobs with ``config.hyperparams`` and resolved ``n_steps``.

    Stable-Baselines3 ``PPO.load`` restores every constructor hyperparameter saved
    in the checkpoint. Explicitly overwriting these fields avoids silently
    training with legacy defaults lr=3e-4 / clip_range=0.2 / minibatch heuristic.
    """
    hp = config.hyperparams
    n_steps = _resolve_n_steps(config)
    if n_steps <= 0:
        raise ValueError(f"sync requires positive n_steps; got {n_steps}.")
    model.learning_rate = float(hp.learning_rate)
    model.clip_range = float(hp.clip_range)
    model.batch_size = int(hp.batch_size)
    model.n_epochs = int(hp.n_epochs)
    model.gamma = float(hp.gamma)
    model.gae_lambda = float(hp.gae_lambda)
    model.ent_coef = float(hp.ent_coef)
    model.vf_coef = float(hp.vf_coef)
    model.max_grad_norm = float(hp.max_grad_norm)
    model.target_kl = float(hp.target_kl)
    model.n_steps = int(n_steps)
    model.policy_kwargs = build_ppo_policy_kwargs(config)


def warn_locked_ppo_recipe_mismatch(
    *,
    learning_rate: float,
    batch_size: int,
    n_epochs: int,
    clip_range: float,
    target_kl: float,
    provenance_notes: Tuple[str, ...],
) -> None:
    msgs: List[str] = []
    if abs(float(learning_rate) - LOCKED_EXPECTED_LEARNING_RATE) > 1e-10:
        msgs.append(
            f"learning_rate={learning_rate!r} "
            f"(locked recipe {LOCKED_EXPECTED_LEARNING_RATE!r})"
        )
    if int(batch_size) != LOCKED_BATCH_SIZE:
        msgs.append(
            f"batch_size={batch_size} "
            f"(locked recipe {LOCKED_BATCH_SIZE})"
        )
    if int(n_epochs) != LOCKED_EXPECTED_N_EPOCHS:
        msgs.append(f"n_epochs={n_epochs} (locked recipe {LOCKED_EXPECTED_N_EPOCHS})")
    tol = 1e-11
    if abs(float(clip_range) - LOCKED_EXPECTED_CLIP_RANGE) > tol:
        msgs.append(
            f"clip_range={clip_range!r} "
            f"(locked recipe {LOCKED_EXPECTED_CLIP_RANGE!r})"
        )
    if abs(float(target_kl) - LOCKED_EXPECTED_TARGET_KL) > 1e-10:
        msgs.append(f"target_kl={target_kl!r} (locked recipe {LOCKED_EXPECTED_TARGET_KL!r})")
    if not msgs:
        return
    prov = "; ".join(provenance_notes)
    msg = (
        "*** PPO_LOCKED_RECIPE_WARNING *** "
        + "Mismatch vs repo KL-stability recipe: "
        + "; ".join(msgs)
        + f" || Provenance: {prov}"
    )
    print(msg + " *** END PPO_LOCKED_RECIPE_WARNING ***", flush=True)
    logger.warning("rl.ppo_trainer:%s", msg)


def warn_locked_recipe_vs_model_fields(model: Any, provenance_notes: Tuple[str, ...]) -> None:
    """Warn when live SB3 fields disagree with LOCKED_EXPECTED_* numbers."""
    lr = _ppo_attr_numeric(model, "learning_rate") or math.nan
    cr = _ppo_attr_numeric(model, "clip_range") or math.nan
    tk = getattr(model, "target_kl", None)
    try:
        tkf = float(tk)
    except (TypeError, ValueError):
        tkf = math.nan
    try:
        bs = int(model.batch_size)
    except Exception:
        bs = -1
    try:
        ne = int(model.n_epochs)
    except Exception:
        ne = -1
    if not math.isfinite(lr) or not math.isfinite(cr) or not math.isfinite(tkf):
        return
    warn_locked_ppo_recipe_mismatch(
        learning_rate=lr,
        batch_size=bs,
        n_epochs=ne,
        clip_range=cr,
        target_kl=tkf,
        provenance_notes=provenance_notes,
    )


def print_ppo_resolved_config_block(
    model: Any,
    config: PPOConfig,
    *,
    policy_kwargs_source: Mapping[str, Any],
) -> None:
    pk_json = json.dumps(
        dict(policy_kwargs_source),
        separators=(",", ":"),
        sort_keys=False,
        default=str,
    )
    tk = getattr(model, "target_kl", None)
    try:
        tk_rep = float(tk) if tk is not None else float("nan")
    except (TypeError, ValueError):
        tk_rep = float("nan")
    gm = getattr(model, "gamma", None)
    gl = getattr(model, "gae_lambda", None)
    try:
        gm_f = float(gm) if gm is not None else float("nan")
    except Exception:
        gm_f = float("nan")
    try:
        gl_f = float(gl) if gl is not None else float("nan")
    except Exception:
        gl_f = float("nan")

    pk = dict(policy_kwargs_source)
    ls = pk.get("log_std_init", config.initial_policy.initial_log_std)

    lines = (
        "PPO_RESOLVED_CONFIG:",
        f"learning_rate={_ppo_schedule_repr(model, 'learning_rate')}",
        f"n_steps={int(getattr(model, 'n_steps', 0))}",
        f"batch_size={int(getattr(model, 'batch_size', 0))}",
        f"n_epochs={int(getattr(model, 'n_epochs', 0))}",
        f"gamma={gm_f}",
        f"gae_lambda={gl_f}",
        f"clip_range={_ppo_schedule_repr(model, 'clip_range')}",
        f"ent_coef={_ppo_schedule_repr(model, 'ent_coef')}",
        f"vf_coef={_ppo_schedule_repr(model, 'vf_coef')}",
        f"target_kl={tk_rep}",
        f"max_grad_norm={_ppo_schedule_repr(model, 'max_grad_norm')}",
        f"log_std_init={ls}",
        f"policy_kwargs={pk_json}",
    )
    print("\n".join(lines), flush=True)


def _warn_locked_recipe_vs_mapping(kwargs: Mapping[str, Any], prov: Tuple[str, ...]) -> None:
    try:
        lr = float(kwargs["learning_rate"])  # type: ignore[arg-type,index]
        cr = float(kwargs["clip_range"])  # type: ignore[arg-type,index]
        tk = float(kwargs["target_kl"])  # type: ignore[arg-type,index]
        bs = int(kwargs["batch_size"])  # type: ignore[arg-type,index]
        ne = int(kwargs["n_epochs"])  # type: ignore[arg-type,index]
    except Exception:
        return
    warn_locked_ppo_recipe_mismatch(
        learning_rate=lr,
        batch_size=bs,
        n_epochs=ne,
        clip_range=cr,
        target_kl=tk,
        provenance_notes=prov,
    )


def _resolve_tensorboard_log_dir(config: PPOConfig) -> Optional[str]:
    """Best-effort tensorboard dir from the config (None if not yet known)."""
    paths = getattr(config, "paths", None)
    tb_dir = getattr(paths, "tensorboard_log_dir", None) if paths is not None else None
    if tb_dir is None:
        return None
    return str(tb_dir)


def build_ppo_model(
    env: Any,
    config: PPOConfig,
    *,
    tensorboard_log_dir: Optional[Union[str, Path]] = None,
    verbose: int = 1,
    extra_kwargs: Optional[dict] = None,
    apply_initial_bias: bool = True,
) -> Any:
    """Create a Stable-Baselines3 PPO model from ``config`` and ``env``.

    Parameters
    ----------
    env
        Either a Gymnasium env (single env after frame stacking) or an SB3
        ``VecEnv``. Must already provide the ``(672,)`` observation and
        ``(2,)`` action spaces; this function calls
        :func:`validate_ppo_env_spaces` first.
    config
        Fully constructed :class:`PPOConfig` (see Step 0).
    tensorboard_log_dir
        Optional override; defaults to a path resolved from ``config.paths``
        if available, else ``None`` (no tensorboard logging). When
        ``ExperimentLayout`` is used by a runner, pass its
        ``tensorboard_log_dir`` here.
    verbose
        Forwarded to SB3 ``PPO`` (default ``1``).
    extra_kwargs
        Optional dict merged into the ``PPO(**kwargs)`` call. Useful when a
        runner needs to pass non-default options (e.g. a custom
        ``learning_rate`` schedule). Keys override defaults derived from
        ``config``.
    apply_initial_bias
        When ``True`` (default) and
        ``config.initial_policy.use_conservative_policy_init`` is ``True``,
        the freshly created actor is biased toward
        :meth:`PPOConfig.initial_action_mean` via
        :func:`apply_conservative_initial_policy_bias`. Pass ``False`` for
        callers that load weights from disk (see :func:`load_ppo_model`),
        which must NOT re-bias a learned policy.
    """
    validate_ppo_config(config)
    validate_ppo_env_spaces(env, config)
    PPO = _import_sb3_ppo()

    hp = config.hyperparams
    n_steps = _resolve_n_steps(config)
    if n_steps <= 0:
        raise ValueError(
            "PPO n_steps must be > 0. Pass a vectorized env so the runner can "
            "compute n_steps via "
            "src.rl.ppo_config.compute_rollout_n_steps(n_envs)."
        )

    seed = int(config._effective_seed())
    device = str(config.training_device)

    tb_dir: Optional[str] = (
        str(tensorboard_log_dir)
        if tensorboard_log_dir is not None
        else _resolve_tensorboard_log_dir(config)
    )

    tk = hp.target_kl
    if tk is None:
        raise ValueError(
            "hyperparams.target_kl is None; keep SB3 KL limiting enabled with a "
            "positive float."
        )
    kwargs: dict = dict(
        policy=str(config.architecture.policy),
        env=env,
        learning_rate=float(hp.learning_rate),
        n_steps=int(n_steps),
        batch_size=int(hp.batch_size),
        n_epochs=int(hp.n_epochs),
        gamma=float(hp.gamma),
        gae_lambda=float(hp.gae_lambda),
        clip_range=float(hp.clip_range),
        ent_coef=float(hp.ent_coef),
        vf_coef=float(hp.vf_coef),
        max_grad_norm=float(hp.max_grad_norm),
        target_kl=float(tk),
        policy_kwargs=build_ppo_policy_kwargs(config),
        tensorboard_log=tb_dir,
        seed=seed,
        device=device,
        verbose=int(verbose),
    )
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    # Always prefer network + log_std_init from PPOConfig so ``extra_kwargs`` cannot
    # silently regress to SB3 exploration defaults (-4.x log_std hacks, etc.).
    kwargs["policy_kwargs"] = build_ppo_policy_kwargs(config)
    if kwargs.get("target_kl") is None:
        raise ValueError(
            "SB3 target_kl ended up None (check extra_kwargs); KL limiting must "
            "stay enabled."
        )

    if str(config.architecture.algorithm).upper() != "PPO":
        raise ValueError(
            "build_ppo_model only supports algorithm='PPO'; got "
            f"{config.architecture.algorithm!r}."
        )

    _warn_locked_recipe_vs_mapping(
        kwargs,
        (
            "build_ppo_model: kwargs before PPO() "
            "(PPOHyperparameterConfig ± extra_kwargs); "
            "SB3 ctor defaults otherwise lr=3e-4 clip=0.2",
        ),
    )

    logger.info(
        "rl.ppo_trainer: building PPO "
        "policy=%s n_steps=%d batch_size=%d n_epochs=%d lr=%g gamma=%g "
        "gae_lambda=%g clip_range=%g ent_coef=%g vf_coef=%g target_kl=%s "
        "max_grad_norm=%g device=%s seed=%d tb=%s pi_arch=%s vf_arch=%s "
        "log_std_init=%g",
        kwargs["policy"],
        kwargs["n_steps"],
        kwargs["batch_size"],
        kwargs["n_epochs"],
        kwargs["learning_rate"],
        kwargs["gamma"],
        kwargs["gae_lambda"],
        kwargs["clip_range"],
        kwargs["ent_coef"],
        kwargs["vf_coef"],
        repr(kwargs["target_kl"]),
        kwargs["max_grad_norm"],
        device,
        seed,
        tb_dir,
        kwargs["policy_kwargs"]["net_arch"]["pi"],
        kwargs["policy_kwargs"]["net_arch"]["vf"],
        kwargs["policy_kwargs"]["log_std_init"],
    )
    model = PPO(**kwargs)

    warn_locked_recipe_vs_model_fields(
        model,
        ("post_construct fresh PPO (SB3-internal schedule wrapping possible)",),
    )

    pk_meta = kwargs["policy_kwargs"]
    if abs(float(pk_meta.get("log_std_init", 0.0)) - LOCKED_EXPECTED_LOG_STD_INIT) > 1e-9:
        print(
            f"*** PPO_POLICY_KW_NOTICE *** log_std_init in policy_kwargs is "
            f"{pk_meta.get('log_std_init')!r} (locked recipe prefers "
            f"{LOCKED_EXPECTED_LOG_STD_INIT!r}) ***",
            flush=True,
        )

    if apply_initial_bias and bool(config.initial_policy.use_conservative_policy_init):
        apply_conservative_initial_policy_bias(model, config)

    attach_ppo_post_train_diagnostics(model, config)
    print_active_ppo_hyperparameter_banner(model, config)

    return model


def _resolve_n_steps(config: PPOConfig) -> int:
    """Resolve PPO ``n_steps`` from config + run-mode resolution.

    Order of precedence:

    1. ``RunModeRuntime.fixed_n_steps`` (only set for ``local_debug``).
    2. ``compute_rollout_n_steps(n_envs_override)`` when an explicit
       ``n_envs_override`` is set on the config.
    3. ``hyperparams.local_n_steps`` (default ``12288``).

    Cloud runners are expected to choose ``n_envs_override`` adaptively
    upstream so this helper falls into branch 2 with a divisor of
    ``rollout_total_batch_size``.
    """
    runtime = config.resolved_run_mode()
    if runtime.fixed_n_steps is not None:
        return int(runtime.fixed_n_steps)
    if config.n_envs_override is not None:
        from src.rl.ppo_config import compute_rollout_n_steps

        return int(
            compute_rollout_n_steps(
                int(config.n_envs_override),
                total_batch_size=int(config.hyperparams.rollout_total_batch_size),
            )
        )
    return int(config.hyperparams.local_n_steps)


# -----------------------------------------------------------------------------
# Trainer
# -----------------------------------------------------------------------------


class PPOTrainer:
    """Thin holder for ``(config, env, model)`` plus train/save/load helpers.

    The trainer purposely does not own vec-env construction, callbacks, or
    checkpoint scheduling. Future runners (local debug, cloud smoke, cloud
    final) build the env, construct the trainer, attach callbacks, and call
    ``learn``.
    """

    def __init__(
        self,
        config: PPOConfig,
        env: Any,
        *,
        tensorboard_log_dir: Optional[Union[str, Path]] = None,
        verbose: int = 1,
    ) -> None:
        self._config = config
        self._env = env
        self._tensorboard_log_dir = tensorboard_log_dir
        self._verbose = int(verbose)
        self._model: Any = None
        self._loaded_from_checkpoint: bool = False
        self._loaded_checkpoint_path: Optional[Path] = None

    # ---- properties --------------------------------------------------------

    @property
    def config(self) -> PPOConfig:
        return self._config

    @property
    def env(self) -> Any:
        return self._env

    @property
    def model(self) -> Any:
        if self._model is None:
            raise RuntimeError(
                "PPOTrainer.model accessed before build_model() / load(). "
                "Call PPOTrainer.build_model() or PPOTrainer.load(...) first."
            )
        return self._model

    # ---- builders ----------------------------------------------------------

    def build_model(
        self,
        *,
        extra_kwargs: Optional[dict] = None,
        apply_initial_bias: bool = True,
    ) -> Any:
        """Create the PPO model and store it on this trainer.

        ``apply_initial_bias`` defaults to ``True`` so a brand-new model gets
        the Step-6 conservative actor biasing (when enabled in config). Pass
        ``False`` for ad-hoc experiments that intentionally start from SB3's
        default initialisation. Loading from a checkpoint goes through
        :meth:`PPOTrainer.load` and never re-applies the bias.
        """
        self._model = build_ppo_model(
            self._env,
            self._config,
            tensorboard_log_dir=self._tensorboard_log_dir,
            verbose=self._verbose,
            extra_kwargs=extra_kwargs,
            apply_initial_bias=bool(apply_initial_bias),
        )
        return self._model

    # ---- learn / save / load ----------------------------------------------

    def learn(
        self,
        total_timesteps: Optional[int] = None,
        callback: Any = None,
        *,
        reset_num_timesteps: Optional[bool] = None,
        progress_bar: bool = False,
    ) -> Any:
        """Train the PPO model.

        ``total_timesteps`` resolution: explicit argument > ``config.total_timesteps``
        > :meth:`PPOConfig.effective_total_timesteps` (run-mode default).
        Raises a clear error when no value can be resolved (e.g. ``cloud_final``
        with no override).

        When the trainer was constructed via :meth:`PPOTrainer.load` (i.e.
        a resumed checkpoint) and ``reset_num_timesteps`` is left as
        ``None``, this defaults to ``False`` -- preserving SB3's
        ``num_timesteps`` so progress and validation cadence keep counting
        from where the checkpoint left off. New training runs default to
        ``True``.
        """
        if self._model is None:
            self.build_model()
        ts = total_timesteps
        if ts is None:
            ts = self._config.total_timesteps
        if ts is None:
            ts = self._config.effective_total_timesteps()
        if ts is None or int(ts) <= 0:
            raise ValueError(
                "PPOTrainer.learn could not resolve a positive total_timesteps. "
                "Pass total_timesteps explicitly, or set "
                "PPOConfig.total_timesteps, or use a run_mode whose default is "
                "non-None (local_debug / cloud_smoke = 100_000; cloud_final has "
                "no implicit default)."
            )
        if reset_num_timesteps is None:
            # Default: brand-new models reset; resumed models continue.
            reset_num_timesteps = not bool(self._loaded_from_checkpoint)
            if self._loaded_from_checkpoint and bool(
                self._config.resume.reset_num_timesteps_on_resume
            ):
                reset_num_timesteps = True
        tb_log_name = self._config.experiment_name or "ppo"
        return self._model.learn(
            total_timesteps=int(ts),
            callback=callback,
            tb_log_name=str(tb_log_name),
            reset_num_timesteps=bool(reset_num_timesteps),
            progress_bar=bool(progress_bar),
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Save the SB3 model to ``path`` (parent dirs are created)."""
        if self._model is None:
            raise RuntimeError(
                "PPOTrainer.save() called before build_model()/load()."
            )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with swap_ppo_train_for_stable_pickling(self._model):
            # ``train`` can pick up non-pickleable state on some Python/SB3 combos;
            # SB3 reconstructs the method on ``load`` anyway.
            self._model.save(str(out), exclude=["train"])
        # SB3 appends ``.zip`` if no suffix is provided; mirror that for the
        # returned path so callers can locate the artefact.
        if out.suffix:
            return out
        zipped = out.with_suffix(".zip")
        return zipped if zipped.exists() else out

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        config: PPOConfig,
        env: Any,
        *,
        tensorboard_log_dir: Optional[Union[str, Path]] = None,
        verbose: int = 1,
    ) -> "PPOTrainer":
        """Construct a trainer from a saved SB3 model on disk."""
        validate_ppo_env_spaces(env, config)
        trainer = cls(
            config,
            env,
            tensorboard_log_dir=tensorboard_log_dir,
            verbose=verbose,
        )
        trainer._model = load_ppo_model(
            path,
            env=env,
            config=config,
            tensorboard_log_dir=tensorboard_log_dir,
        )
        trainer._loaded_from_checkpoint = True
        trainer._loaded_checkpoint_path = Path(path)
        return trainer

    @property
    def loaded_from_checkpoint(self) -> bool:
        """Whether this trainer was created via :meth:`PPOTrainer.load`."""
        return bool(self._loaded_from_checkpoint)

    @property
    def loaded_checkpoint_path(self) -> Optional[Path]:
        """Resume checkpoint path (if any). ``None`` for fresh trainers."""
        return self._loaded_checkpoint_path


# -----------------------------------------------------------------------------
# Resume / load helper
# -----------------------------------------------------------------------------


def load_ppo_model(
    path: Union[str, Path],
    *,
    env: Any,
    config: PPOConfig,
    tensorboard_log_dir: Optional[Union[str, Path]] = None,
) -> Any:
    """Load an SB3 PPO model from ``path`` using ``config.training_device``.

    No automatic checkpoint discovery; the caller passes the path explicitly.
    """
    validate_ppo_config(config)
    ckpt_display = str(Path(path))
    PPO = _import_sb3_ppo()
    p = Path(path)
    tb_dir: Optional[str] = (
        str(tensorboard_log_dir)
        if tensorboard_log_dir is not None
        else _resolve_tensorboard_log_dir(config)
    )
    model = PPO.load(
        str(p),
        env=env,
        device=str(config.training_device),
        tensorboard_log=tb_dir,
    )
    pre_restore = snapshot_sb3_ppo_training_hyperparams(model)

    def _differs(key: str, expect: float | int) -> bool:
        pv = pre_restore.get(key)
        if pv is None:
            return False
        try:
            if isinstance(expect, int):
                return int(pv) != int(expect)
            return abs(float(pv) - float(expect)) > 1e-9
        except Exception:
            return False

    legacy_bits: List[str] = []
    if _differs("learning_rate", LOCKED_EXPECTED_LEARNING_RATE):
        legacy_bits.append(f"lr={pre_restore.get('learning_rate')}")
    if _differs("batch_size", LOCKED_BATCH_SIZE):
        legacy_bits.append(f"batch_size={pre_restore.get('batch_size')}")
    if _differs("n_epochs", LOCKED_EXPECTED_N_EPOCHS):
        legacy_bits.append(f"n_epochs={pre_restore.get('n_epochs')}")
    if _differs("clip_range", LOCKED_EXPECTED_CLIP_RANGE):
        legacy_bits.append(f"clip_range={pre_restore.get('clip_range')}")
    if _differs("target_kl", LOCKED_EXPECTED_TARGET_KL):
        legacy_bits.append(f"target_kl={pre_restore.get('target_kl')}")

    sync_sb3_ppo_training_hyperparams_from_config(model, config)

    if legacy_bits:
        print(
            "*** PPO_CHECKPOINT_RESTORED_LEGACY_TRAINING_FIELDS *** "
            f"In checkpoint {ckpt_display} SB3 restored {', '.join(legacy_bits)} — "
            "these were overwritten by PPOHyperparameterConfig + resolved n_steps "
            "(see docs: SB3 pickles optimizer-related ctor args into the zip). "
            "Policy weights / log_std tensors remain from the checkpoint. "
            "*** END PPO_CHECKPOINT_RESTORED_LEGACY_TRAINING_FIELDS ***",
            flush=True,
        )

    warn_locked_recipe_vs_model_fields(
        model,
        (
            f"after load+sync from checkpoint {ckpt_display}; "
            "compare against LOCKED_EXPECTED_* in ppo_config",
        ),
    )

    attach_ppo_post_train_diagnostics(model, config)
    print_active_ppo_hyperparameter_banner(model, config)
    return model


# -----------------------------------------------------------------------------
# Conservative initial policy bias (Step 6)
# -----------------------------------------------------------------------------


def _import_torch() -> Any:
    try:
        return import_module("torch")
    except ImportError as exc:  # pragma: no cover - guarded
        raise ImportError(
            "torch is required to apply the conservative initial policy bias. "
            "Install with `pip install torch` (already pulled in by "
            "stable-baselines3)."
        ) from exc


def apply_conservative_initial_policy_bias(model: Any, config: PPOConfig) -> Any:
    """Bias a freshly-built PPO actor toward the conservative initial action.

    The actor's output layer (``model.policy.action_net``) is overwritten
    so that, on any observation, the **initial** mean action is

    ``[config.action.initial_basal_multiplier,
       config.action.initial_micro_bolus]`` -- by default ``[0.8, 0.0]`` in
    environment action units.

    Mechanism
    ---------
    With :func:`torch.no_grad`:

    - ``action_net.weight`` is zeroed (mean is independent of observation).
    - ``action_net.bias`` is copied to the conservative target.

    Notes
    -----
    - This bias is applied **once** to a brand-new model and is not reset
      during training. PPO will update the actor mean and ``log_std``
      via SGD, so the policy can deviate from ``[0.8, 0.0]`` after a few
      gradient steps.
    - All actor / critic parameters remain trainable; this function does
      not call ``requires_grad_(False)`` anywhere.
    - Loaded checkpoints (:func:`load_ppo_model`) intentionally do **not**
      go through this function so that learned weights are preserved.
    - Action clipping to the env action space is still performed by SB3 at
      inference time; the safety shield remains the clinical layer.
    """
    torch = _import_torch()
    nn = torch.nn

    policy = getattr(model, "policy", None)
    if policy is None:
        raise ValueError(
            "Model passed to apply_conservative_initial_policy_bias has no "
            "`.policy` attribute; expected an SB3 PPO model."
        )
    action_net = getattr(policy, "action_net", None)
    if action_net is None:
        raise ValueError(
            "model.policy.action_net is missing; conservative biasing supports "
            "SB3 ActorCriticPolicy with a Gaussian distribution head."
        )
    if not isinstance(action_net, nn.Linear):
        raise ValueError(
            "model.policy.action_net must be torch.nn.Linear; got "
            f"{type(action_net).__name__}. Conservative biasing only supports "
            "the default MlpPolicy actor head."
        )
    expected_action_dim = int(config.action.action_dim)
    if int(action_net.out_features) != expected_action_dim:
        raise ValueError(
            "model.policy.action_net.out_features="
            f"{action_net.out_features}; expected {expected_action_dim} "
            "(matches config.action.action_dim)."
        )

    initial_mean = config.initial_action_mean()
    if len(initial_mean) != expected_action_dim:
        raise ValueError(
            "config.initial_action_mean() length "
            f"{len(initial_mean)} != action_dim {expected_action_dim}."
        )

    bias_tensor = torch.tensor(
        list(initial_mean),
        dtype=action_net.bias.dtype,
        device=action_net.bias.device,
    )
    with torch.no_grad():
        action_net.weight.zero_()
        action_net.bias.copy_(bias_tensor)

    logger.info(
        "rl.ppo_trainer: applied conservative initial actor bias "
        "(weight=0, bias=%s, log_std_init=%g).",
        list(initial_mean),
        float(config.initial_policy.initial_log_std),
    )
    return model


def inspect_initial_policy_action(
    model: Any,
    *,
    env: Any = None,
    sample_obs: Any = None,
    deterministic: bool = True,
) -> Any:
    """Predict a single action from a PPO model for debugging.

    Useful right after :func:`build_ppo_model` returns to confirm that, with
    conservative initialization enabled, the deterministic action is close
    to ``[0.8, 0.0]``.

    Provide either an ``env`` (``env.reset()`` is called once to obtain a
    sample observation) or a ``sample_obs`` numpy array. Returns the
    ``np.ndarray`` action produced by ``model.predict``.
    """
    if sample_obs is None and env is None:
        raise ValueError(
            "inspect_initial_policy_action requires either `env` or `sample_obs`."
        )
    if sample_obs is None:
        reset_out = env.reset()
        if isinstance(reset_out, tuple):
            sample_obs = reset_out[0]
        else:  # SB3 VecEnv-style reset returns just the observation array.
            sample_obs = reset_out
    action, _ = model.predict(sample_obs, deterministic=bool(deterministic))
    return action


# -----------------------------------------------------------------------------
# Optional manual smoke-check helper (NOT a training entrypoint)
# -----------------------------------------------------------------------------


def _manual_dummy_check() -> dict:  # pragma: no cover - manual debug path
    """Build (but do not train) a PPO model on a tiny dummy env. Manual only.

    Run with ``python -c "from src.rl.ppo_trainer import _manual_dummy_check; \
    print(_manual_dummy_check())"``.
    """
    import numpy as np

    spaces = _import_gym_spaces()
    import gymnasium as gym

    cfg = PPOConfig()

    class _Dummy(gym.Env):
        observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(cfg.observation.stacked_obs_dim,),
            dtype=np.float32,
        )
        action_space = spaces.Box(
            low=np.array([0.0, 0.0], dtype=np.float32),
            high=np.array([1.5, 0.20], dtype=np.float32),
            dtype=np.float32,
        )

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(self.observation_space.shape, dtype=np.float32), {}

        def step(self, action):
            return (
                np.zeros(self.observation_space.shape, dtype=np.float32),
                0.0,
                False,
                False,
                {},
            )

    trainer = PPOTrainer(cfg, _Dummy())
    trainer.build_model()
    return {
        "n_steps": int(trainer.model.n_steps),
        "policy_kwargs": trainer.model.policy_kwargs,
        "device": str(trainer.model.device),
    }
