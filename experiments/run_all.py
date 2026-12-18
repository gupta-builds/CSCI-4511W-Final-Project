import argparse
import ctypes
import json
import logging
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

from config import BASE_SEED, BUDGET_S, C_PUCT, N_OPENINGS, PROJECT_DIR, RESULTS_DIR, RUNS_DIR, TIMING_CSV, TRAINING_CSV
from experiments import make_tables, plots, runners
from experiments.matches import make_openings
from experiments.stats import AGENTS, pairing_score, read_games, strongest_handcrafted, write_elo
from learning.network import configure_threads
from learning.train import is_alive, liveness, load_net

LOG = logging.getLogger("run_all")

STAGES = ["wait_training", "g3_check", "round_robin", "stats", "ablations", "cross_inference", "make_tables", "plots"]
MATCH_STAGES = ["round_robin", "ablations", "cross_inference"]
RUNGS = ["drop_cross_variant_a", "ablations_100_games", "round_robin_prefix"]
PLAN_SECONDS = {"round_robin": 3.2, "ablations": 3.3, "cross_inference": 3.6}
POST_SECONDS = 600
POLL_SECONDS = 30
SEED2_GRACE_SECONDS = 900
ACTIVITY_SECONDS = 1800
RETRIES = 3
RETRY_WAIT_SECONDS = 60
MIN_GAMES_FOR_RATE = 20
G3_GAMES = 100
SMOKE_G3_GAMES = 10
HARD_STOP = "2026-12-18T19:00:00"
TRAIN_HARD_STOP = "2026-12-18T16:30:00"
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
STILL_ACTIVE = 259


class ChainStopped(Exception):
    """Raised when the training and match chain cannot continue and must stop."""


def set_execution_state(flags):
    """Set Windows execution state flags and return the previous state, or 0 off Windows."""
    if sys.platform != "win32":
        return 0
    function = ctypes.windll.kernel32.SetThreadExecutionState
    function.argtypes = [ctypes.c_uint32]
    function.restype = ctypes.c_uint32
    return function(flags)


class SleepGuard:
    """Context manager that keeps the system awake while the block runs."""
    def __init__(self, setter=set_execution_state):
        self.setter = setter

    def __enter__(self):
        # Keeps Windows awake for the whole chain so a sleep does not interrupt or skew the timed matches.
        self.setter(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        return self

    def __exit__(self, *exc):
        self.setter(ES_CONTINUOUS)
        return False


class FileTime(ctypes.Structure):
    """Windows FILETIME structure holding the low and high 32 bits."""
    _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]


def system_times():
    """Return the idle, kernel and user times of the machine as integers."""
    idle, kernel, user = FileTime(), FileTime(), FileTime()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    return [(t.high << 32) | t.low for t in (idle, kernel, user)]


def cpu_percent(sample=1.0, sleep=time.sleep):
    """Return the overall CPU busy percentage over a short sample, or None off Windows."""
    if sys.platform != "win32":
        return None
    # Two counter readings a second apart give the busy share, since the counters only grow.
    first = system_times()
    sleep(sample)
    second = system_times()
    idle = second[0] - first[0]
    total = (second[1] - first[1]) + (second[2] - first[2])
    return None if total <= 0 else 100.0 * (1.0 - idle / total)


def pid_alive(pid):
    """Return True if the process with this pid is still running."""
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, 0, pid)
    if not handle:
        return False
    code = ctypes.c_ulong()
    ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return bool(ok) and code.value == STILL_ACTIVE


def kill_training(pid):
    """Stop a training process by pid, but only if its command line is the training module."""
    probe = subprocess.run(["powershell", "-NoProfile", "-Command",
                            f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"],
                           capture_output=True, text=True)
    if "learning.train" not in probe.stdout:
        LOG.warning("pid %d is not a training process, so it is left alone", pid)
        return False
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
    return True


def read_pids(path):
    """Read pids.txt and return a map from run name to its python child pid."""
    pids = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            found = re.match(r"^(\w+)\b.*?python child (\d+)", line)
            if found:
                pids[found.group(1)] = int(found.group(2))
    return pids


def parse_time(text):
    """Parse an ISO time string."""
    return datetime.fromisoformat(text)


def stamp(moment):
    """Format a time as year-month-day hour:minute:second."""
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def write_json(path, data):
    """Write JSON through a temporary file and replace the target, retrying on a Windows lock."""
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    for attempt in range(5):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            time.sleep(0.2)


class Driver:
    """Drive the post-training stages in order, saving progress to status.json."""
    def __init__(self, options, clock=datetime.now, sleep=time.sleep, score_fn=None, alive=pid_alive,
                 kill=kill_training, load=None, live_fn=None):
        self.options = options
        self.clock = clock
        self.sleep = sleep
        self.alive = alive
        self.kill = kill
        self.load = load or cpu_percent
        self.score_fn = score_fn
        self.live_fn = live_fn
        out = options.out
        self.state_dir = Path(out) if out else RUNS_DIR
        self.results_dir = Path(out) / "results" if out else RESULTS_DIR
        self.report_dir = Path(out) / "report" if out else PROJECT_DIR / "report"
        self.runs_dir = RUNS_DIR
        self.hard_stop = parse_time(options.hard_stop)
        self.train_hard_stop = parse_time(options.train_hard_stop)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.state_dir / "status.json"
        self.status = self.load_status()
        self.games_path = runners.games_path(self.results_dir)

    def fresh_status(self):
        """Return the status dict for a chain that has not started."""
        smoke = self.options.smoke
        return {"stage": None, "state": "starting", "started": stamp(self.clock()), "restarts": 0, "finished": {},
                "stage_started": None, "games_done": 0, "games_planned": 0, "eta": None, "chain_eta": None,
                "rates": {}, "progress": {}, "rungs": [], "last_error": None, "checkpoint": None, "seed2_checkpoint": None,
                "strongest": None, "g3": {}, "detail": None, "pid": os.getpid(),
                "settings": {"round_robin_openings": runners.SMOKE_OPENINGS if smoke else N_OPENINGS,
                             "ablation_games": 2 * runners.SMOKE_OPENINGS if smoke else runners.ABLATION_GAMES,
                             "cross_games": 2 * runners.SMOKE_OPENINGS if smoke else runners.CROSS_GAMES,
                             "cross_variant_a": True, "round_robin_cut": False}}

    def load_status(self):
        """Load status.json and count a restart, or start a fresh status."""
        if self.status_path.exists():
            data = json.loads(self.status_path.read_text())
            data["restarts"] += 1
            data["pid"] = os.getpid()
            return data
        return self.fresh_status()

    def note_progress(self, stage, done, planned):
        """Record the games done and planned for a stage."""
        self.status.setdefault("progress", {})[stage] = {"done": done, "planned": planned}
        self.status.update({"games_done": done, "games_planned": planned})

    def save(self):
        """Stamp the status with the current time and write it to status.json."""
        self.status["updated"] = stamp(self.clock())
        write_json(self.status_path, self.status)

    def settings(self):
        """Return the settings dict holding the current match sizes and cut decisions."""
        return self.status["settings"]

    def pairings_of(self, stage):
        """Return the pairings that a stage plays."""
        if stage == "round_robin":
            return runners.round_robin_pairings()
        if stage == "ablations":
            strongest = self.status["strongest"]
            return runners.ablation_pairings(strongest) if strongest else []
        return runners.cross_pairings(self.settings()["cross_variant_a"] and bool(self.status["seed2_checkpoint"]))

    def planned_games(self, stage):
        """Return how many games a stage plays under the current settings."""
        s = self.settings()
        if stage == "round_robin":
            return 2 * len(runners.round_robin_pairings()) * s["round_robin_openings"]
        if stage == "ablations":
            return 4 * s["ablation_games"]
        return (2 if s["cross_variant_a"] else 1) * s["cross_games"]

    def games_done(self, stage):
        """Return how many games for the stage's pairings are already in the games file."""
        pairings = self.pairings_of(stage)
        return runners.played_count(self.games_path, pairings) if pairings else 0

    def rate(self, stage):
        """Return the measured seconds per game of a stage, or the planned estimate."""
        return self.status["rates"].get(stage) or PLAN_SECONDS[stage]

    def games_left(self, stage):
        """Return how many games of a stage remain to be played."""
        if stage == "round_robin" and self.settings()["round_robin_cut"]:
            return 0
        return max(0, self.planned_games(stage) - self.games_done(stage))

    def projected_end(self, from_stage):
        """Return the time the chain would end if it ran the remaining stages from this one."""
        seconds = POST_SECONDS
        for stage in MATCH_STAGES[MATCH_STAGES.index(from_stage):]:
            seconds += self.games_left(stage) * self.rate(stage)
        return self.clock() + timedelta(seconds=seconds)

    def record_rung(self, index, reason, effect):
        """Append a cut-ladder rung to the status and save it."""
        entry = {"rung": index + 1, "name": RUNGS[index], "at": stamp(self.clock()), "reason": reason,
                 "effect": effect}
        self.status["rungs"].append(entry)
        LOG.warning("cut ladder rung %d (%s): %s, %s", index + 1, RUNGS[index], reason, effect)
        self.save()

    def check_ladder(self, stage):
        """Apply cut rungs while the projected end of the stage passes the hard stop."""
        while True:
            end = self.projected_end(stage)
            if end <= self.hard_stop:
                return
            index = len(self.status["rungs"])
            if index >= len(RUNGS):
                LOG.warning("projected end %s passes the hard stop and no rung is left", stamp(end))
                return
            if index == 2 and (stage != "round_robin" or
                               runners.completed_openings(self.games_path, runners.learned_pairings()) < 1):
                return
            self.apply_rung(index, stage, f"projected end {stamp(end)} passes {stamp(self.hard_stop)}")

    def apply_rung(self, index, stage, reason):
        """Apply one cut-ladder rung to the settings."""
        s = self.settings()
        if index == 0:
            effect = "variant (a) dropped" if s["cross_variant_a"] else "variant (a) was already out"
            s["cross_variant_a"] = False
        elif index == 1:
            effect = f"ablations from {s['ablation_games']} to 100 games"
            s["ablation_games"] = min(s["ablation_games"], 100)
        else:
            effect = "round robin stops at the openings finished"
            s["round_robin_cut"] = True
        self.record_rung(index, reason, effect)

    def drop_variant_a(self, reason):
        """Switch off cross-inference variant (a) and record the rung once."""
        self.settings()["cross_variant_a"] = False
        if not any(r["name"] == RUNGS[0] for r in self.status["rungs"]):
            self.record_rung(0, reason, "variant (a) dropped")

    def must_stop_matches(self):
        """Return True once the clock has reached the hard stop time."""
        return self.clock() >= self.hard_stop

    def log_load(self, label):
        """Log the machine load and any training process still alive before a stage."""
        percent = self.load()
        LOG.info("cpu load before %s: %s", label, "unknown" if percent is None else f"{percent:.0f} percent")
        alive = [run for run, pid in read_pids(self.runs_dir / "pids.txt").items() if self.alive(pid)]
        if alive:
            LOG.warning("training processes still alive before %s: %s", label, ", ".join(alive))

    def begin(self, stage):
        """Mark a stage as running, reset its counters, and save the status."""
        self.status.update({"stage": stage, "state": "running", "stage_started": stamp(self.clock()),
                            "games_done": 0, "games_planned": 0, "eta": None, "detail": None})
        LOG.info("stage %s starts", stage)
        self.save()

    def finish(self, stage):
        """Record the finish time of a stage and save the status."""
        self.status["finished"][stage] = stamp(self.clock())
        LOG.info("stage %s finished", stage)
        self.save()

    def run(self):
        """Run the unfinished stages in order and return an exit code, or 0 if DONE exists."""
        done_marker = self.state_dir / "DONE"
        if done_marker.exists():
            LOG.info("DONE exists, nothing to do")
            return 0
        LOG.info("driver starts, restart count %d, pid %d", self.status["restarts"], os.getpid())
        self.save()
        try:
            with SleepGuard():
                for stage in STAGES:
                    if stage in self.status["finished"]:
                        LOG.info("stage %s was finished earlier, skipped", stage)
                        continue
                    self.run_stage(stage)
                self.status.update({"stage": "done", "state": "complete", "eta": None, "chain_eta": None})
                done_marker.write_text(f"finished {stamp(self.clock())}\n")
                LOG.info("chain complete")
                self.save()
                return 0
        except ChainStopped as error:
            self.status.update({"state": "failed", "last_error": str(error)})
            LOG.error("chain stopped: %s", error)
            self.save()
            return 3
        except KeyboardInterrupt:
            self.status["state"] = "stopped"
            LOG.error("interrupted")
            self.save()
            return 130

    def run_stage(self, stage):
        """Run one stage with retries, and raise ChainStopped after the last failed attempt."""
        for attempt in range(1, RETRIES + 1):
            self.begin(stage)
            try:
                getattr(self, "stage_" + stage)()
                self.status["last_error"] = None
                self.finish(stage)
                return
            except ChainStopped:
                raise
            except Exception:
                error = traceback.format_exc()
                LOG.error("stage %s failed on attempt %d of %d\n%s", stage, attempt, RETRIES, error)
                self.status.update({"state": "retrying", "last_error": f"{stage}: {error.strip().splitlines()[-1]}"})
                self.save()
                if attempt == RETRIES:
                    raise ChainStopped(f"stage {stage} failed {RETRIES} times: {self.status['last_error']}")
                self.sleep(RETRY_WAIT_SECONDS)

    def recently_active(self, run):
        """Return True when a run's files changed within the activity window."""
        folder = self.runs_dir / run
        files = [folder / "train.err"] + list(folder.glob("it_*.pt"))
        times = [f.stat().st_mtime for f in files if f.exists()]
        return bool(times) and self.clock().timestamp() - max(times) < ACTIVITY_SECONDS

    def training_state(self, run):
        """Return whether a run has a done marker, whether it is alive, and its pid."""
        marker = self.runs_dir / run / "done.json"
        pid = read_pids(self.runs_dir / "pids.txt").get(run)
        alive = bool(pid and self.alive(pid)) or (not marker.exists() and self.recently_active(run))
        return marker.exists(), alive, pid

    def stage_wait_training(self):
        """Choose the checkpoints to evaluate, waiting for training to end or reach its stop time."""
        o = self.options
        if o.final_ckpt:
            self.status["checkpoint"] = str(o.final_ckpt)
            self.status["seed2_checkpoint"] = str(o.seed2_ckpt) if o.seed2_ckpt else None
            if not o.seed2_ckpt:
                self.drop_variant_a("no second-seed checkpoint given")
            self.status["detail"] = "checkpoints given on the command line"
            return
        started = self.clock()
        grace_from = None
        while True:
            main_done, main_alive, main_pid = self.training_state(o.train_run)
            second_done, second_alive, second_pid = self.training_state(o.seed2_run)
            self.status.update({"state": "waiting", "detail": f"{o.train_run} done={main_done} alive={main_alive}; "
                                f"{o.seed2_run} done={second_done} alive={second_alive}"})
            self.save()
            if main_done or not main_alive:
                if second_done or not second_alive:
                    break
                grace_from = grace_from or self.clock()
                if (self.clock() - grace_from).total_seconds() > SEED2_GRACE_SECONDS:
                    LOG.warning("second seed is still training after the grace period")
                    break
            if self.clock() >= self.train_hard_stop:
                LOG.warning("training hard stop reached, stopping the training processes")
                for pid, alive in ((main_pid, main_alive), (second_pid, second_alive)):
                    if pid and alive:
                        self.kill(pid)
                break
            self.sleep(POLL_SECONDS)
        main_done, _, _ = self.training_state(o.train_run)
        if not main_done:
            LOG.warning("no done marker for %s, using its latest checkpoint", o.train_run)
        checkpoint = runners.latest_checkpoint(self.runs_dir / o.train_run)
        if checkpoint is None:
            raise ChainStopped(f"no checkpoint found for run {o.train_run}")
        second_done, _, _ = self.training_state(o.seed2_run)
        second = runners.latest_checkpoint(self.runs_dir / o.seed2_run) if second_done else None
        self.status["checkpoint"] = str(checkpoint)
        self.status["seed2_checkpoint"] = str(second) if second else None
        if second is None:
            self.drop_variant_a("G3: the second seed has not finished")
        LOG.info("waited %.0f s, checkpoint %s, second seed %s", (self.clock() - started).total_seconds(),
                 checkpoint, second)

    def score_checkpoint(self, path):
        """Play the checkpoint against Random and return its score and the number of games."""
        score = self.score_fn
        if score is None:
            from learning.tune import score_against_random as score
        games = SMOKE_G3_GAMES if self.options.smoke else G3_GAMES
        configure_threads()
        net = load_net(path, "cpu")
        return score(net, make_openings(N_OPENINGS)[:games], self.options.budget, BASE_SEED, C_PUCT), games

    def checkpoint_liveness(self, path):
        """Return the liveness statistics of a checkpoint, using live_fn when one was given."""
        if self.live_fn is not None:
            return self.live_fn(path)
        return liveness(load_net(path, "cpu"))

    def stage_g3_check(self):
        """Score the final checkpoint against random play and stop the chain if it is dead or weak."""
        self.log_load("the G3 check")
        score, games = self.score_checkpoint(self.status["checkpoint"])
        stats = self.checkpoint_liveness(self.status["checkpoint"])
        alive = is_alive(stats)
        self.status["g3"]["final"] = {"score": score, "games": games, "value_std": stats["value_std"],
                                      "logit_std": stats["logit_std"], "alive": alive}
        LOG.info("G3: final checkpoint scores %.3f over %d games against random, value std %.4f, logit std %.4f",
                 score, games, stats["value_std"], stats["logit_std"])
        self.save()
        if not alive:
            raise ChainStopped(f"G3 failed: the final checkpoint is dead, it gives nearly the same output for every "
                               f"position (value std {stats['value_std']:.4f}, logit std {stats['logit_std']:.4f}), "
                               f"whatever its score of {score:.3f} against random")
        if not score > 0.5:
            raise ChainStopped(f"G3 failed: the final checkpoint scored {score:.3f} over {games} games against "
                               f"random and must score above 0.5")
        if self.status["seed2_checkpoint"]:
            second, games = self.score_checkpoint(self.status["seed2_checkpoint"])
            second_stats = self.checkpoint_liveness(self.status["seed2_checkpoint"])
            second_alive = is_alive(second_stats)
            self.status["g3"]["seed2"] = {"score": second, "games": games, "value_std": second_stats["value_std"],
                                          "logit_std": second_stats["logit_std"], "alive": second_alive}
            LOG.info("G3: second seed scores %.3f over %d games against random, alive %s", second, games,
                     second_alive)
            if not second > 0.5 or not second_alive:
                self.status["seed2_checkpoint"] = None
                self.drop_variant_a(f"G3: the second seed scored {second:.3f} against random and alive is "
                                    f"{second_alive}")
            self.save()

    def match_progress(self, stage, start_total, started_at):
        """Return the progress counters and the per-game callback that updates the status and the ladder."""
        state = {"total": start_total, "new": 0}
        per_opening = max(1, len(self.pairings_of(stage)) * 2)

        def on_game(row, result):
            state["total"] += 1
            state["new"] += 1
            elapsed = time.perf_counter() - started_at
            if state["new"] >= MIN_GAMES_FOR_RATE:
                self.status["rates"][stage] = elapsed / state["new"]
            left = max(0, self.planned_games(stage) - state["total"])
            self.note_progress(stage, state["total"], self.planned_games(stage))
            self.status.update({"eta": stamp(self.clock() + timedelta(seconds=left * self.rate(stage))),
                                "chain_eta": stamp(self.projected_end(stage))})
            self.save()
            if stage != "cross_inference" and state["total"] % per_opening == 0:
                self.check_ladder(stage)

        return state, on_game

    def stage_round_robin(self):
        """Play the round robin, resuming from the games already in the CSV."""
        self.check_ladder("round_robin")
        runners.repair_games_csv(self.games_path)
        pairings = runners.round_robin_pairings()
        start = runners.played_count(self.games_path, pairings)
        self.note_progress("round_robin", start, self.planned_games("round_robin"))
        self.save()
        if start:
            LOG.info("resuming the round robin with %d games already in %s", start, self.games_path)
        state, on_game = self.match_progress("round_robin", start, time.perf_counter())

        learned = runners.learned_pairings()

        def stop():
            return self.must_stop_matches() or (self.settings()["round_robin_cut"] and
                                                runners.partial_openings(self.games_path, learned) == 0)

        self.log_load("the round robin")
        runners.run_round_robin(self.results_dir, self.status["checkpoint"], self.settings()["round_robin_openings"],
                                self.options.budget, on_game, stop)
        openings_done = runners.completed_openings(self.games_path, learned)
        if openings_done < self.settings()["round_robin_openings"]:
            LOG.warning("round robin ended with %d of %d openings", openings_done,
                        self.settings()["round_robin_openings"])
            self.settings()["round_robin_openings"] = openings_done
        self.note_progress("round_robin", state["total"], self.planned_games("round_robin"))
        self.save()

    def stage_stats(self):
        """Fit the Elo ratings, pick the strongest hand-crafted agent and test the success criterion."""
        limit = self.settings()["round_robin_openings"]
        rows = [r for r in read_games(self.games_path) if r["black"] in AGENTS and r["white"] in AGENTS
                and int(r["opening_id"]) < limit]
        table = write_elo(rows, self.results_dir / "elo.csv")
        strongest = strongest_handcrafted(rows)
        self.status["strongest"] = strongest
        result = pairing_score(rows, "learned", strongest)
        self.status["success_criterion"] = {"strongest": strongest, "score": result["score"], "low": result["low"],
                                            "high": result["high"], "met": bool(result["low"] > 0.5)}
        LOG.info("elo: %s", ", ".join(f"{e['agent']} {e['elo']:.0f}" for e in table))
        LOG.info("strongest hand-crafted agent: %s; learned scores %.3f (%.3f, %.3f) against it", strongest,
                 result["score"], result["low"], result["high"])
        self.save()

    def stage_matches(self, stage, runner):
        """Run an ablation or cross-inference block with progress, ladder checks and resume."""
        if not self.status["strongest"] and stage == "ablations":
            rows = [r for r in read_games(self.games_path) if r["black"] in AGENTS and r["white"] in AGENTS]
            self.status["strongest"] = strongest_handcrafted(rows)
        self.check_ladder(stage)
        runners.repair_games_csv(self.games_path)
        start = self.games_done(stage)
        planned = self.planned_games(stage)
        self.note_progress(stage, start, planned)
        self.save()
        if start:
            LOG.info("resuming %s with %d games already present", stage, start)
        state, on_game = self.match_progress(stage, start, time.perf_counter())

        def stop():
            return self.must_stop_matches() or state["total"] >= self.planned_games(stage)

        self.log_load(stage)
        runner(on_game, stop)
        self.note_progress(stage, state["total"], self.planned_games(stage))
        self.save()

    def stage_ablations(self):
        """Play the head ablation matches."""
        def runner(on_game, stop):
            runners.run_ablations(self.results_dir, self.status["checkpoint"], self.status["strongest"],
                                  self.settings()["ablation_games"], self.options.budget, on_game, stop)

        self.stage_matches("ablations", runner)

    def stage_cross_inference(self):
        """Play the cross-inference matches."""
        def runner(on_game, stop):
            second = self.status["seed2_checkpoint"] if self.settings()["cross_variant_a"] else None
            runners.run_cross_inference(self.results_dir, self.status["checkpoint"], second,
                                        self.settings()["cross_games"], self.options.budget, on_game, stop)

        self.stage_matches("cross_inference", runner)

    def stage_make_tables(self):
        """Write the LaTeX tables from the result files."""
        written = make_tables.make_tables(self.results_dir, TIMING_CSV, self.report_dir)
        LOG.info("tables written: %s", ", ".join(written))

    def stage_plots(self):
        """Write the figures from the result files."""
        written = plots.make_figures(self.results_dir, TRAINING_CSV, self.options.train_run, self.report_dir)
        LOG.info("figures written: %s", ", ".join(written))


def parse_args(argv=None):
    """Parse the command line options for the chain driver."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--final-ckpt", type=Path, default=None)
    parser.add_argument("--seed2-ckpt", type=Path, default=None)
    parser.add_argument("--train-run", default="v2")
    parser.add_argument("--seed2-run", default="v2_seed2")
    parser.add_argument("--hard-stop", default=HARD_STOP)
    parser.add_argument("--train-hard-stop", default=TRAIN_HARD_STOP)
    parser.add_argument("--budget", type=float, default=BUDGET_S)
    return parser.parse_args(argv)


def main(argv=None):
    """Set up logging to driver.log and stderr, then run the chain and return its exit code."""
    options = parse_args(argv)
    state_dir = Path(options.out) if options.out else RUNS_DIR
    state_dir.mkdir(parents=True, exist_ok=True)
    handlers = [logging.FileHandler(state_dir / "driver.log", mode="a", encoding="utf-8"),
                logging.StreamHandler(sys.stderr)]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=handlers,
                        force=True)
    return Driver(options).run()


if __name__ == "__main__":
    sys.exit(main())
