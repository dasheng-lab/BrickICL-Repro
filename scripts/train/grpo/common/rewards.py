"""Pose F-beta plus weighted geometric validity for GRPO."""
import importlib.util
import os
import sys
from pathlib import Path

import bricknet

SRC = Path(os.environ.get("SRC", str(Path(__file__).resolve().parents[4])))
STEP11 = SRC / "scripts/train/assembly_order/metrics"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bricknet.score import score_text  # noqa: E402

from brickicl.eval.match import realize  # noqa: E402,F401  (re-exported: callers cache realize(prefix + target))

_spec = importlib.util.spec_from_file_location("step11_metrics", STEP11 / "metrics.py")
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)
score_completion, pose_f1, parses = _m.score_completion, _m.pose_f1, _m.parses

MAX_PARTS = 100

# files outside ~/RL whose content decides a reward; hashed into every run_config.json (common/io.py)
EXTERNAL = [
    STEP11 / "metrics.py",
    SRC / "src" / "brickicl" / "eval" / "match.py",
    Path(bricknet.__file__).resolve().parent / "score.py",
    Path(bricknet.__file__).resolve().parent / "collision.py",
    Path(bricknet.__file__).resolve().parent / "tree.py",
]


def f_beta(sample, n_target, beta=1.0, key="m_pose"):
    """(1 + b^2) m / (b^2 n_t + n_p); beta=1 is step 11's pose_f1 (2 m / (n_p + n_t))."""
    b2 = beta * beta
    return (1 + b2) * sample[key] / (b2 * n_target + sample["n_generated"])


def completion(prefix, target, text, n_prefix, k, ref=None, colour=False, beta=1.0, fail=0.0):
    """Quantities of one completion and its reward. ref: optional cached realize(prefix + target).

    reward = F-beta (pose, or pose and colour with colour=True) if the text parses, else `fail`.
    f1 and f1_color are always the step 11 F1, whatever beta, so runs with different rewards compare."""
    s = score_completion(prefix, target, text, n_prefix, ref)
    s["f1"] = pose_f1(s, k)
    s["f1_color"] = pose_f1(s, k, "m_pose_color")
    s["parses"] = parses(s)
    s["exact"] = s["parses"] and s["n_generated"] == k and s["m_pose_color"] == k
    s["reward_f1"] = (s["f1_color"] if colour else s["f1"]) if s["parses"] else 0.0  # the r1 reward
    s["reward"] = f_beta(s, k, beta, "m_pose_color" if colour else "m_pose") if s["parses"] else fail
    return s


def part_count(prefix, text, n_prefix, part_id):
    """How many parts named part_id (as realize names it) the completion writes; parsed parts only."""
    parts, _, _ = realize(prefix + text)
    return sum(str(p.part_id) == part_id for p in parts[n_prefix:])


def cap(text, max_parts=MAX_PARTS):
    """The first max_parts parts of a path text (part 1 is one line, every later part two)."""
    return "\n".join(text.rstrip("\n").split("\n")[: 2 * max_parts - 1])


def generation(text, collision=True):
    """From-scratch sample: lengths of its valid and collision-free heads, and two candidate rewards.

    reward_frac  collision-free head / parts written: the proposal's "validity" (1.0 for a clean 1-part sample)
    reward_len   collision-free head / 100: favours long clean builds
    Which one to train on is decided in step 3; both are kept.
    """
    t = cap(text)
    n_actions, invalid, collisions = score_text(t, collision)
    valid = n_actions if invalid is None else invalid
    clean = None if collisions is None else min([valid] + list(collisions))
    head = valid if clean is None else clean
    return {
        "n_actions": n_actions,
        "valid_len": valid,
        "collision_free_len": clean,
        "parses": invalid is None,
        "collider_missing": collision and collisions is None,
        "reward_frac": head / n_actions if n_actions else 0.0,
        "reward_len": head / MAX_PARTS,
    }

# Physical-validity term from Eqs. (6)-(7); lambda=0 retains the pose reward.
_pose_completion = completion
def completion(prefix, target, text, n_prefix, k, ref=None, colour=False, beta=1.0, fail=0.0):
    from bricknet import parse_sample, decode_graph, tree_to_graph
    from bricknet.collision import CollisionScene
    from bricknet.core import FixedEdge
    import numpy as np
    lam = float(os.environ.get("GRPO_VALIDITY_WEIGHT", "0.5"))
    result = _pose_completion(prefix,target,text,n_prefix,k,ref,colour,beta,fail)
    result["reward_pose"] = result["reward"]
    if not text.strip():
        valid_fraction = 0.0
        attempted = valid = colliding = 0
    else:
        full=prefix+text
        if not full.endswith("\n"): full+="\n"
        attempted=max(0,(full.count("\n")+2)//2-n_prefix)
        parsed=parse_sample(full);valid=max(0,len(parsed.tree.parts)-n_prefix)
        transforms=decode_graph(tree_to_graph(parsed.tree))
        fixed={i+1:e.parent for i,e in enumerate(parsed.tree.edges) if isinstance(e,FixedEdge)}
        seen=set();colliding=0
        with CollisionScene() as scene:
            for i,(part,mat) in enumerate(zip(parsed.tree.parts,transforms)):
                mat=np.asarray(mat,dtype=np.float64);key=(part.part_id,mat.tobytes())
                hit=key in seen or bool(scene.check(part.part_id,mat,exclude=fixed.get(i,-1),first_only=True))
                seen.add(key);scene.add(part.part_id,mat)
                if i>=n_prefix and hit:colliding+=1
        valid_fraction=(valid-colliding)/attempted if attempted else 0.0
    assert 0 <= valid_fraction <= 1
    result.update(validity=valid_fraction,n_attempted=attempted,n_valid=valid,n_colliding_added=colliding)
    result["reward"] = result["reward_pose"] + lam*valid_fraction
    return result
