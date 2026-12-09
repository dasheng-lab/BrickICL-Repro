"""First-n Pose F1 and color-aware set success in the shared prefix frame."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def prefix_text(text, n_parts):
    count = 2 * n_parts - 1
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    if count < 1 or len(lines) < count:
        return None
    return "\n".join(lines[:count]) + "\n"


def matched_count(parts, poses, target, target_poses, color=False):
    from brickicl.eval.match import same_pose
    matrix = np.zeros((len(parts), len(target)), dtype=np.int8)
    for i, part in enumerate(parts):
        for j, gold in enumerate(target):
            if (part.part_id == gold.part_id
                    and (not color or part.color == gold.color)
                    and same_pose(part.part_id, poses[i], target_poses[j])):
                matrix[i, j] = 1
    return int(matrix[linear_sum_assignment(-matrix)].sum()) if matrix.size else 0


def score_completion(prefix, target, completion, n_prefix=None):
    from brickicl.eval.match import realize
    context, _, error = realize(prefix)
    reference, ref_poses, ref_error = realize(prefix + target)
    # A prompt may end with an edge whose node is the first generated token.
    # Validate the complete reference, rather than rejecting this prompt boundary.
    if ref_error is not None:
        raise ValueError("The complete prefix-plus-target reference must parse")
    cut = len(context) if n_prefix is None else n_prefix
    if cut != len(context):
        raise ValueError("n_prefix does not match the number of parsed context bricks")
    gold, gold_poses = reference[cut:], ref_poses[cut:]
    n = len(gold)
    if not n:
        raise ValueError("An eligible target contains at least one newly generated brick")
    full = prefix + completion
    first = prefix_text(full, cut + n)
    predicted, poses, pred_error = realize(first if first is not None else full)
    parts, poses = predicted[cut:cut + n], poses[cut:cut + n]
    hits = matched_count(parts, poses, gold, gold_poses)
    complete = first is not None and pred_error is None and len(predicted) == cut + n
    success = complete and matched_count(parts, poses, gold, gold_poses, color=True) == n
    return {"pose_f1": 2 * hits / (len(parts) + n), "success": bool(success),
            "n_scored": len(parts), "target_parts": n}
