"""Cross-episode memory for the LLM controller ("lessons").

During an episode the controller records, per epoch, what it observed and what it applied (after the
safety guard). When the episode ends, `extract` turns that trajectory into lessons:

    situation (observable signature) + the action that was in force when the trouble ended
    + how many violated epochs it took + how often this has been seen.

In later episodes the controller retrieves the most similar lessons (nearest neighbour on the signature)
and puts them into the prompt. Lessons never contain the scenario name: the controller only gets what it
could observe (SLA target, offered load, link quality, which classes are violated).

Lessons are written by code from the controller's own trajectory (not by the LLM), so they are reliable and
reproducible. They can contain actions that the safety guard applied, which is stated in the README.
"""
import json, os
import numpy as np

# feature weights: urllc target, urllc load, embb load, urllc cqi, embb cqi, urllc violated, embb overloaded.
# Retrieval uses the REGIME only (SLA target, offered load, link quality); the two violation flags have weight 0,
# so a lesson stays visible after its fix works (otherwise the model would drift back to the old setting).
FEAT_W = np.array([3.0, 1.0, 0.5, 0.5, 0.5, 0.0, 0.0])


def is_bad(last, names):
    """Trouble flag from the metrics of the last epoch."""
    u, e = last[names[0]], last[names[1]]
    return bool(u["violation_rate"] > 0.01 or e["violation_rate"] > 0.2 or e["served_ratio"] < 0.9)


def signature(last, names):
    """Observable situation features (all roughly in 0..1)."""
    u, e = last[names[0]], last[names[1]]
    return [u["d_max_ms"] / 10.0, u["offered_mbps"] / 40.0, e["offered_mbps"] / 500.0,
            u["cqi_mean"] / 15.0, e["cqi_mean"] / 15.0,
            float(u["violation_rate"] > 0.01), float(e["violation_rate"] > 0.2 or e["served_ratio"] < 0.9)]


def dist(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(np.sum(FEAT_W * d * d)))


def approx_utility(last, names, energy_cpu_j, cfg):
    """The controller's own estimate of the reward of the last epoch (same formula as netsim.reward.utility, without the
    reconfiguration term, which the controller cannot see)."""
    r = cfg.get("reward", {})
    offered = sum(m["offered_mbps"] for m in last.values())
    served = sum(m["throughput_mbps"] for m in last.values()) / max(offered, 1e-9)
    excess = max(0.0, last[names[0]]["violation_rate"] - r.get("eps", 0.01))
    others = [last[n]["violation_rate"] for n in names[1:]]
    rej = [1 - last[n]["n_admitted"] / max(last[n]["n_users"], 1) for n in names[1:]]
    energy = float(energy_cpu_j or 0.0) + sum(last[n].get("energy_tx_j", 0.0) for n in names)
    return float(served - r.get("w_reject", 0.5) * np.mean(rej) - r.get("w_viol", 20.0) * excess
                 - r.get("w_viol_other", 2.0) * np.mean(others) - r.get("w_energy", 0.2) * energy / r.get("energy_ref_j", 10.0))


def _fmt(x):
    return [round(float(v), 2) for v in x]


class LessonStore:
    def __init__(self, path=None, k=2, max_dist=0.6, merge_dist=0.3, min_epochs=3):
        self.path, self.k, self.max_dist, self.merge_dist = path, int(k), float(max_dist), float(merge_dist)
        self.min_epochs = int(min_epochs)      # a stretch of trouble shorter than this is treated as noise (no lesson)
        self.lessons = []
        if path and os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                try:
                    self.lessons.append(json.loads(line))
                except Exception:
                    pass

    def __len__(self):
        return len(self.lessons)

    # ------------------------------------------------------------ writing
    def save(self):
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                for l in self.lessons:
                    f.write(json.dumps(l) + "\n")

    def add(self, lesson):
        """Merge with a similar lesson of the same kind (keep the better one), else append."""
        for old in self.lessons:
            if old["kind"] == lesson["kind"] and dist(old["sig"], lesson["sig"]) <= self.merge_dist:
                old["count"] += 1
                if lesson["kind"] == "resolved":
                    better = lesson["epochs"] < old["epochs"]
                elif lesson["kind"] == "best_effort":
                    better = lesson["score"] < old["score"]
                else:
                    better = lesson["epochs"] > old["epochs"]
                if better:
                    for key in ("epochs", "weights", "compute_share", "admit_frac", "sig", "info", "score", "start", "best"):
                        if key in lesson:
                            old[key] = lesson[key]
                return "merged"
        self.lessons.append(lesson)
        return "new"

    @staticmethod
    def _score(res):
        """How bad an outcome was (same spirit as the reward: URLLC violations count much more). eMBB is measured over ALL
        its users: a rejected user counts as a failed one, otherwise rejecting everybody would look perfect (the violation
        rate is computed over admitted users only)."""
        if "util" in res:                       # v2: the controller's own estimate of the reward (lower = worse here)
            return -float(res["util"])
        adm = res.get("adm", 1.0)
        return 20.0 * res["u"] + 2.0 * (1.0 - adm * (1.0 - res["e"]))

    def extract(self, traj, names):
        """traj: list of dict(epoch, sig, bad, action, result) in decision order (result = metrics seen at the next
        decision, i.e. the outcome of that action). Returns the number of lessons stored.

        For every stretch of trouble:
          resolved     trouble ended while the regime was unchanged -> the action in force is what fixed it
          best_effort  trouble ended only because the regime changed (event over), or the episode ended; some tried
                       setting did better than the others -> remember the best one and what it achieved
          unresolved   nothing tried helped -> remember that this did not work
        """
        n, i, stored = len(traj), 0, 0
        while i < n:
            if not traj[i]["bad"]:
                i += 1
                continue
            i0, k = i, i + 1
            while k < n and not (not traj[k]["bad"] and (k + 1 >= n or not traj[k + 1]["bad"])):
                k += 1
            ended = k < n
            span = traj[i0:(k if ended else n)]
            sig0 = traj[i0]["sig"]
            regime_changed = ended and dist(sig0, traj[k]["sig"]) > 0.5
            scored = [(self._score(t["result"]), t) for t in span if t.get("result")]
            lesson = None
            base = dict(sig=_fmt(sig0), count=1,
                        info=dict(d_max_ms=round(sig0[0] * 10, 1), embb_offered_mbps=round(sig0[2] * 500),
                                  urllc_violated=bool(sig0[5]), embb_overloaded=bool(sig0[6])))
            if ended and not regime_changed and k - i0 < self.min_epochs:
                lesson = None                                                # too short: a spike that ended by chance
            elif ended and not regime_changed:
                a = traj[k - 1]["action"]
                lesson = dict(base, kind="resolved", epochs=k - i0, weights=a["weights"],
                              compute_share=a["compute_share"], admit_frac=a["admit_frac"])
            elif scored:
                # Compare outcomes only at comparable load: the offered eMBB load is set by the scenario, not by the
                # controller, so a low score in a quiet epoch says nothing about the action. The reference is the
                # worst epoch (the real trouble); candidates must have a similar load, and must be a different action.
                worst_s, worst = max(scored, key=lambda t: t[0])
                ref_load = worst["sig"][2]
                comp = [(s_, t) for s_, t in scored if abs(t["sig"][2] - ref_load) <= 0.1 * max(ref_load, 0.1)
                        and t["action"]["admit_frac"] != worst["action"]["admit_frac"]
                        or (s_, t) == (worst_s, worst)]
                best_s, best = min(comp, key=lambda t: t[0])
                if "util" in worst["result"]:                                 # v2: utility improved by at least 0.05
                    helped = (worst_s - best_s) >= 0.05 and len(span) >= self.min_epochs
                else:
                    helped = worst_s >= 0.05 and best_s < 0.7 * worst_s
                if helped and best is not worst:
                    a = best["action"]
                    lesson = dict(base, kind="best_effort", epochs=len(span), score=round(best_s, 3),
                                  start=dict(u=round(worst["result"]["u"], 3), e=round(worst["result"]["e"], 3),
                                             adm=round(worst["result"].get("adm", 1.0), 2),
                                             util=round(worst["result"].get("util", 0.0), 3)),
                                  best=dict(u=round(best["result"]["u"], 3), e=round(best["result"]["e"], 3),
                                            adm=round(best["result"].get("adm", 1.0), 2),
                                            util=round(best["result"].get("util", 0.0), 3)),
                                  weights=a["weights"], compute_share=a["compute_share"], admit_frac=a["admit_frac"])
                elif not ended and len(span) >= 3:                           # still violated, nothing helped
                    a = traj[-1]["action"]
                    lesson = dict(base, kind="unresolved", epochs=len(span), weights=a["weights"],
                                  compute_share=a["compute_share"], admit_frac=a["admit_frac"])
            if lesson:
                self.add(lesson); stored += 1
            i = k + 1 if ended else n
        if stored:
            self.save()
        return stored

    # ------------------------------------------------------------ reading
    PRIORITY = {"resolved": 0.0, "best_effort": 0.1, "unresolved": 0.2}

    def retrieve(self, sig):
        scored = [(dist(sig, l["sig"]), l) for l in self.lessons]
        scored = [(d, l) for d, l in scored if d <= self.max_dist]
        scored.sort(key=lambda t: (round(t[0], 2) + self.PRIORITY[t[1]["kind"]], t[1]["epochs"]))
        return [l for _, l in scored[: self.k]]

    @staticmethod
    def text(l):
        i = l["info"]
        sit = f"urllc target {i['d_max_ms']:.0f} ms, embb offered about {i['embb_offered_mbps']} Mbps"
        nm = lambda v: json.dumps(dict(zip(("urllc", "embb", "mmtc"), v)))
        act = f"weights={nm(l['weights'])}, compute_share={nm(l['compute_share'])}, admit_frac={nm(l['admit_frac'])}"
        if l["kind"] == "resolved":
            return (f"Situation: {sit}. What worked (violations ended after {l['epochs']} violated epoch(s), "
                    f"seen {l['count']}x): {act}.")
        if l["kind"] == "best_effort":
            b, s0 = l["best"], l.get("start") or {}
            if "util" in b:
                return (f"Situation: {sit}. Best setting seen so far (reward estimate {b['util']:+.2f} with {b.get('adm', 1.0):.0%} of embb "
                        f"users admitted, versus {s0.get('util', 0.0):+.2f} with {s0.get('adm', 1.0):.0%} admitted for the worst setting tried; "
                        f"higher is better; seen {l['count']}x): {act}.")
            return (f"Situation: {sit}. Best setting seen so far (after it: urllc violation {b['u']:.0%}, embb violation "
                    f"{b['e']:.0%} with {b.get('adm', 1.0):.0%} of embb users admitted; before it: urllc {s0.get('u') or 0:.0%}, "
                    f"embb {s0.get('e') or 0:.0%} with {s0.get('adm', 1.0):.0%} admitted; seen {l['count']}x): {act}.")
        return (f"Situation: {sit}. This did NOT work (still violated after {l['epochs']} epochs, "
                f"seen {l['count']}x): {act}.")