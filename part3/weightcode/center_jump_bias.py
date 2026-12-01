
import numpy as np

HYPOTHESIS = (
    "The model fails on commands that combine jump with other words because the jump embedding, trained only in "
    "the row 'jump' alone, lies far from the walk/look/run cluster (norm ~1.7x, cos ~0.25), so the attention and "
    "MLP circuits that parse structure misread it. Replacing the jump embedding by the mean of the walk, look and "
    "run embeddings makes the network parse jump as an ordinary primitive whose identity is neutral (the centre of "
    "the 3 trained identities): at jump action slots the walk/look/run logits then lead JUMP by only ~8, whereas in "
    "every known command the gold logit leads JUMP by >= ~13-15. Raising the JUMP output bias by c, the midpoint "
    "between the largest centre-slot lead and the smallest known-command margin measured on the experience, makes "
    "the centre slots answer JUMP and leaves the argmax of known commands unchanged."
)
PREDICTED_EFFECT = (
    "Target commands: about 99% of rows become fully correct (structure is right for ~99.9% of jump commands; "
    "the remaining failures are slots where leakage of the other part's identity gives walk/look/run a lead above "
    "c). Known commands: no command without jump is touched by the embedding change; the JUMP bias raise breaks "
    "only rows whose smallest gold-minus-JUMP margin is below c (about 2 of ~13k non-jump commands), so score_old "
    "is about 0 (at worst -1 or -2)."
)

def _names(layout):
    emb = head_b = None
    for L in layout["layers"]:
        if L.get("op") == "embedding":
            emb = L["weight"]
        if L.get("op") == "linear":
            head_b = L["bias"]
    return emb, head_b

def update(student, experience):
    params = student["params"]
    layout = student["layout"]
    forward = student["forward"]
    emb_name, head_bias_name = _names(layout)
    tok = {t["name"]: t["id"] for t in layout["input"]["tokens"]}
    classes = list(layout["classes"])
    prims = ["walk", "look", "run"]
    j_tok = tok["jump"]
    j_cls = classes.index("I_JUMP")
    p_cls = [classes.index("I_" + p.upper()) for p in prims]
    p_tok = [tok[p] for p in prims]

    E = params[emb_name].astype(np.float64)
    new_row = E[p_tok].mean(0)                     # neutral primitive: centre of walk/look/run
    d_emb = np.zeros_like(E)
    d_emb[j_tok] = new_row - E[j_tok]

    x_old = np.asarray(experience["x_old"]); y_old = np.asarray(experience["y_old"])
    # (1) smallest gold-minus-JUMP margin on known commands the model answers correctly
    lg = forward(params, x_old).astype(np.float64)
    out = y_old >= 0
    row_ok = np.all((lg.argmax(-1) == y_old) | ~out, axis=1)
    gold = np.take_along_axis(lg, np.clip(y_old, 0, None)[..., None], -1)[..., 0]
    margins = (gold - lg[..., j_cls])[out & row_ok[:, None]]
    m_lo = float(margins.min())
    # (2) largest lead of walk/look/run over JUMP at jump action slots, on experience rows with one
    #     primitive replaced by jump (same structure, so its action slots are where y_old has that primitive)
    p2 = dict(params)
    Enew = params[emb_name].astype(np.float64) + d_emb
    p2[emb_name] = Enew.astype(params[emb_name].dtype)
    leads = []
    for t_id, c_id in zip(p_tok, p_cls):
        rows = np.any(x_old == t_id, axis=1)
        if not rows.any():
            continue
        xs = np.where(x_old[rows] == t_id, j_tok, x_old[rows])
        lgs = forward(p2, xs).astype(np.float64)
        sl = y_old[rows] == c_id
        leads.append((lgs[..., p_cls].max(-1) - lgs[..., j_cls])[sl])
    leads = np.concatenate(leads)
    g_hi = float(leads.max())
    c = 0.5 * (m_lo + g_hi)
    print("m_lo %.3f g_hi %.3f lead_mean %.3f c %.3f" % (m_lo, g_hi, float(leads.mean()), c))

    hb = params[head_bias_name]
    d_hb = np.zeros(hb.shape, dtype=np.float64)
    d_hb[j_cls] = c
    return {emb_name: d_emb, head_bias_name: d_hb}
