"""Re-render demo rollouts from a saved checkpoint — deterministic best play
on the current (colorized) env, without retraining.

  uv run python scripts/render_tennis.py out/phase1_params
  uv run python scripts/render_tennis.py out/phase2_params --phase2 --serves 8
  uv run python scripts/render_tennis.py out/rally_r0_params --rally out/phase2_params \
      --serves 3 --gif docs/phase3_demo.gif
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # repo root for envs/

import jax
import jax.numpy as jp
from brax.io import html, model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from envs.rally import RallyTennis
from envs.tennis import PHASE2_CONFIG, Tennis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("params", type=Path)
    ap.add_argument("--phase2", action="store_true")
    ap.add_argument("--serves", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--gif", type=Path, default=None, help="also render an animated gif (offscreen MuJoCo)"
    )
    ap.add_argument(
        "--rally",
        type=Path,
        metavar="OPPONENT_PARAMS",
        help="Phase 3: play against this frozen opponent, show the --serves longest rallies",
    )
    ap.add_argument("--scan", type=int, default=1000, help="serves to search with --rally")
    args = ap.parse_args()

    if args.rally:
        if not args.gif:
            ap.error("--rally needs --gif")
        return _rally(args)

    env = Tennis(PHASE2_CONFIG) if args.phase2 else Tennis()
    # mirror ppo.train's default network factory so saved params fit
    nets = ppo_networks.make_ppo_networks(
        env.observation_size,
        env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
    )
    inference = ppo_networks.make_inference_fn(nets)(
        model.load_params(args.params), deterministic=True
    )

    jit_reset, jit_step, jit_infer = jax.jit(env.reset), jax.jit(env.step), jax.jit(inference)
    rng = jax.random.PRNGKey(args.seed)
    frames, wins = [], 0
    metric = "returned" if args.phase2 else "interception"
    for i in range(args.serves):
        rng, r = jax.random.split(rng)
        state = jit_reset(r)
        for _ in range(300):
            frames.append(state.pipeline_state)
            rng, r = jax.random.split(rng)
            act, _ = jit_infer(state.obs, r)
            state = jit_step(state, act)
            if state.done:
                break
        won = bool(state.metrics[metric] == 1.0)
        wins += won
        print(f"serve {i + 1}: {'✓ ' + metric if won else '✗'}")

    out = args.out or args.params.parent / f"{args.params.name.replace('_params', '')}_rollout.html"
    out.write_text(html.render(env.sys.tree_replace({"opt.timestep": env.dt}), frames))
    print(f"{wins}/{args.serves} {metric}  ->  {out}  ({len(frames)} frames)")
    if args.gif:
        _write_gif(env, [ps.q for ps in frames], args.gif)


def _rally(args) -> None:
    """Highlights, not a sample: play --scan serves, render the longest rallies."""
    from scripts.train_rally import opponent_fn

    env = RallyTennis()
    env.set_opponent(opponent_fn(model.load_params(args.rally)))
    learner = opponent_fn(model.load_params(args.params))

    def play(rng):
        def step(carry, _):
            state, over = carry
            nxt = env.step(state, learner(state.obs))
            crossed = nxt.metrics["rally_length"] * (1.0 - over)
            return (nxt, jp.maximum(over, nxt.done)), (state.pipeline_state.q, crossed, over)

        state = env.reset(rng)
        return jax.lax.scan(step, (state, jp.float32(0.0)), None, length=400)[1]

    # keep the scanned trajectories: replaying a seed unbatched can diverge
    qs, crossed, over = jax.jit(jax.vmap(play))(
        jax.random.split(jax.random.PRNGKey(args.seed), args.scan)
    )
    lengths = crossed.sum(axis=1)
    best = jp.argsort(-lengths)[: args.serves]
    print(f"{args.scan} serves: mean rally {lengths.mean():.2f} crossings, max {lengths.max():.0f}")
    print("histogram:", jp.bincount(lengths.astype(int)).tolist())
    print("showing:", [(int(i), int(lengths[i])) for i in best])
    _write_gif(env, [q for i in best for q in qs[i][over[i] == 0.0]], args.gif)


def _write_gif(env: Tennis, qs, out: Path, every: int = 2) -> None:
    """Offscreen MuJoCo render — no browser, no screen recording."""
    import mujoco
    from PIL import Image

    m = env.sys.mj_model
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height=360, width=560)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0.5, 1.0]
    cam.distance = 15
    cam.elevation = -20
    cam.azimuth = 155
    imgs = []
    for q in qs[::every]:
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=cam)
        imgs.append(Image.fromarray(r.render()))
    imgs[0].save(
        out, save_all=True, append_images=imgs[1:], duration=int(1000 * env.dt * every), loop=0
    )
    print(f"gif: {out} ({len(imgs)} frames, {out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
