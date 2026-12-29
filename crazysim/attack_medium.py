"""Range-falsification attacker for CrazySim (ranging-stack cross-check, Stage C/D).

A subclass of ranging-stack's radio medium (sim/crazysim/uwb_medium.py, imported,
not copied) that emulates ONE compromised drone at the radio level, so the
real ranging-stack firmware of every drone -- including the attacker's own -- runs
unmodified. Selected with CrazySim's --plugin FILE:AttackMedium; configured
by an "attack" object in the medium's JSON config:

  attacker      0-based index of the compromised drone (address = index + 1)
  victims       0-based indices whose links with the attacker are falsified
  modes         list, any of:
                "report"      attacker as RESPONDER: the range it broadcasts in
                              its REPORT ('D') is replaced by true + bias
                              (numeric fabrication, paper Sec. 3.2.2). Its own
                              firmware computed the honest value.
                "delay_resp"  attacker as RESPONDER: its RESPONSE ('Q') to a
                              victim initiator leaves the antenna 2*bias/c late
                              while its timestamps stay as scheduled (RF-layer
                              delayed-TX lie). The DS-TWR result -- computed by
                              the attacker's honest firmware and reproduced by
                              any recomputation from the reported stamps -- is
                              enlarged by ~bias.
                "final_stamp" attacker as INITIATOR: resp_rx[k] of a victim
                              responder in its FINAL ('G') is shifted by
                              2*bias/c, so the HONEST responder computes and
                              reports a range enlarged by ~bias.
  profile       "staircase" | "ramp" | "constant" | "fictitious_point"
  onset_s       simulation time of attack onset [s]
  step_m, step_every_s, max_m   staircase; ramp uses max_m over ramp_s;
                constant uses max_m. Negative max_m = range reduction.
  fictitious_point: bias for peer p = |q - p| - |a - p| with
                q = a + displacement(t) * u, u the unit vector from the swarm
                centroid to the attacker at onset, displacement ramping
                0 -> max_m over ramp_s; applied to every peer (victims ignored).
  chaos:        signed, time-varying bias per peer,
                b_p(t) = A(t) * sin(2*pi*(t - onset)/period_s + phi_p), A ramping
                0 -> max_m over ramp_s, phi_p = 2*pi*p/n_peers * phase_mix (a fixed
                permutation, so neighbouring peers get opposite signs). Applied to
                every peer (victims ignored). Signed, so use it with "report" and
                "final_stamp" ("delay_resp" can only lengthen and clips b < 0).
                Purpose: maximum disruption (demo of the threat), not stealth.
  sophistication "naive" | "smart" -- recorded only; it changes what the
                OFFLINE detector is told the attacker reported as Rb/Db.

Every falsification is logged to the trace as {"ev": "attack", ...} so the
offline detector and the analysis know the ground truth.
"""
from __future__ import annotations
import os, sys, math, struct
import numpy as np

RANGING = os.environ.get("RANGING_ROOT", "./ranging")
sys.path.insert(0, os.path.join(RANGING, "sim", "crazysim"))
import uwb_medium as um                      # noqa: E402
from uwb_medium import UwbMedium              # noqa: E402
# Algorithm 1 (same schedule as ilv_schedule.c), loaded by path like
# uwb_medium loads uwb_link, so the CrazySim venv needs no ranging-stack package.
_proto = um.importlib.util.spec_from_file_location(
    "ranging_uwb_protocol", os.path.join(RANGING, "simulator", "core", "uwb_protocol.py"))
uwb_protocol = um.importlib.util.module_from_spec(_proto)
sys.modules[_proto.name] = uwb_protocol
_tmp = {}
import types as _types                          # noqa: E402
for _name in ("simulator", "simulator.core"):  # its one package import:
    if _name not in sys.modules:                # simulator.core.uwb_link
        _tmp[_name] = sys.modules[_name] = _types.ModuleType(_name)
if "simulator.core.uwb_link" not in sys.modules:
    _tmp["simulator.core.uwb_link"] = sys.modules["simulator.core.uwb_link"] = um.load_uwb_link()
try:
    _proto.loader.exec_module(uwb_protocol)
finally:
    for _name in _tmp:
        sys.modules.pop(_name, None)

HDR = 9          # 802.15.4 header with short addresses (mu_protocol.c HDR_LEN)
C = 299_792_458.0


class AttackMedium(UwbMedium):
    def __init__(self, sim, config_path, seed):
        super().__init__(sim, config_path, seed)
        a = dict(self.cfg.get("attack", {}))
        self.att = int(a.get("attacker", -1))
        self.victims = set(int(v) for v in a.get("victims", []))
        self.modes = set(a.get("modes", []))
        self.profile = a.get("profile", "staircase")
        self.onset = float(a.get("onset_s", math.inf))
        self.step_m = float(a.get("step_m", 0.3))
        self.step_every = float(a.get("step_every_s", 1.0))
        self.max_m = float(a.get("max_m", 3.0))
        self.ramp_s = float(a.get("ramp_s", 20.0))
        self.period_s = float(a.get("period_s", 8.0))
        self.phase_mix = int(a.get("phase_mix", 5))
        self._u = None                       # fictitious-point direction
        self.n_attack_events = 0
        rows = dict(uwb_protocol.balanced_schedule(len(self.nodes)))
        self._resp_row = [r - 1 for r in rows.get(self.att + 1, [])]   # empty: attacker never initiates
        self._emit({"ev": "attack_config", **a})

    # ---- bias law -------------------------------------------------------
    def _magnitude(self, t: float) -> float:
        if t < self.onset:
            return 0.0
        dt = t - self.onset
        sgn = 1.0 if self.max_m >= 0 else -1.0
        m = abs(self.max_m)
        if self.profile == "constant":
            return sgn * m
        if self.profile == "staircase":
            return sgn * min(m, math.floor(dt / self.step_every) * abs(self.step_m))
        if self.profile in ("ramp", "fictitious_point", "chaos"):
            return sgn * m * min(1.0, dt / self.ramp_s)
        raise ValueError(self.profile)

    def bias_m(self, peer: int, t: float) -> float:
        if self.att < 0 or t < self.onset:
            return 0.0
        if self.profile == "fictitious_point":
            a = self.antenna_pos(self.att, t)[:2]
            if self._u is None:
                cen = np.mean([self.antenna_pos(i, t)[:2] for i in range(len(self.nodes))], axis=0)
                v = a - cen
                self._u = v / (np.linalg.norm(v) or 1.0)
            p = self.antenna_pos(peer, t)[:2]
            q = a + self._magnitude(t) * self._u
            return float(np.linalg.norm(q - p) - np.linalg.norm(a - p))
        if self.profile == "chaos":
            n = len(self.nodes)
            phi = 2 * math.pi * ((peer * self.phase_mix) % n) / n
            return self._magnitude(t) * math.sin(2 * math.pi * (t - self.onset) / self.period_s + phi)
        return self._magnitude(t) if peer in self.victims else 0.0

    def _log(self, t, kind, peer, bias, **kw):
        self.n_attack_events += 1
        self._emit({"ev": "attack", "t": t, "kind": kind, "attacker": self.att, "peer": peer,
                    "bias_m": bias, **kw})

    # ---- numeric fabrication (REPORT) and initiator stamp lie (FINAL) ---
    def _cmd_tx(self, node, t, p):
        if node.idx == self.att and t >= self.onset:
            flags, dx, flen = struct.unpack_from("<BIH", p)
            data = bytearray(p[7:7 + flen - 2])
            if len(data) > HDR and "report" in self.modes and data[HDR] == ord("D"):
                count = data[HDR + 2]
                for e in range(count):
                    off = HDR + 3 + 3 * e
                    peer = data[off] - 1
                    b = self.bias_m(peer, t)
                    if b:
                        cm = (data[off + 1] << 8) | data[off + 2]
                        new = max(0, min(0xFFFF, cm + int(round(100 * b))))
                        data[off + 1], data[off + 2] = new >> 8, new & 0xFF
                        self._log(t, "report", peer, b, cm_honest=cm, cm_sent=new)
            elif len(data) > HDR and "final_stamp" in self.modes and data[HDR] == ord("G"):
                cnt = data[HDR + 3]
                # sub-slot k = position of the responder in the attacker's
                # schedule row (Algorithm 1, 1-based addresses)
                for k, peer in enumerate(self._resp_row):
                    b = self.bias_m(peer, t)
                    if b:
                        off = HDR + 4 + 4 + 4 * k
                        v = int.from_bytes(data[off:off + 4], "little")
                        dt_ticks = int(round(2 * b / C * um.TICKS_PER_S))
                        data[off:off + 4] = ((v + dt_ticks) & 0xFFFFFFFF).to_bytes(4, "little")
                        self._log(t, "final_stamp", peer, b, k=k, d_ticks=dt_ticks)
            p = bytes(p[:7]) + bytes(data) + bytes(p[7 + flen - 2:])
        super()._cmd_tx(node, t, p)

    # ---- virtual promiscuous receptions (third-party witness) -----------
    # In ranging-stack a drone's radio is on only in its own blocks, and the frame
    # filter drops frames addressed to others, so a third drone normally
    # receives neither the POLL nor the RESPONSE of an exchange it is not
    # part of. The witness of paper Sec. 6.3/7.2 needs idle drones to
    # listen promiscuously. For every POLL/RESPONSE/FINAL and every other
    # drone this records the RX stamp that drone's own radio would have
    # produced (its clock, antenna delay and the link model's timing error
    # and loss) as {"ev": "wit", ...}; real receptions are in "rx" events.
    def _sample_reception(self, f, s, r, d, t_rm):
        rec = super()._sample_reception(f, s, r, d, t_rm)
        if self.cfg.get("witness_trace", True):
            ft = self._ftype(f.data)
            if ft in ("P", "Q", "G"):
                stamp = (self.local(r, rec.t_rmarker + rec.error_s) - r.cfg.rx_ant) & um.MASK40
                self._emit({"ev": "wit", "t": rec.t_rmarker, "node": r.idx, "uid": f.uid, "src": s.idx,
                            "type": ft, "stamp": stamp, "lost": bool(rec.lost), "d": d,
                            "rsl": rec.rsl_mean_dbm})
        return rec

    # ---- RF-layer delayed TX of the attacker's RESPONSE ------------------
    def _ev_tx_start(self, t, src, f):
        ft = self._ftype(f.data)
        if src == self.att and ft == "Q" and "delay_resp" in self.modes:
            init = int.from_bytes(f.data[5:7], "little") - 1
            b = self.bias_m(init, f.t_dig)
            if b > 0:   # a transmission can only be late, not early
                sender = self.nodes[src]
                d_ticks = int(round(2 * b / C * um.TICKS_PER_S))
                sender.tx_delay_err += d_ticks
                try:
                    self._log(f.t_dig, "delay_resp", init, b, d_ticks=d_ticks)
                    return super()._ev_tx_start(t, src, f)
                finally:
                    sender.tx_delay_err -= d_ticks
        return super()._ev_tx_start(t, src, f)
