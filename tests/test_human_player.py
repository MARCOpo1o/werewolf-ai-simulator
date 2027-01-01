import importlib.util
import json
import random
import re
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest import mock

from werewolf.engine.game import GameEngine
from werewolf.engine.limits import PUBLIC_MESSAGE_MAX_CHARS, WOLF_MESSAGE_MAX_CHARS
from werewolf.llm.fake_provider import FakeProvider, success_result
from werewolf.llm.registry import ProviderBuildResult, ProviderBuildStatus
from werewolf.reporting.repository import GameRepository


class GameProvider(FakeProvider):
    def __init__(self, *, first_votes=None, first_victim=5):
        super().__init__()
        self.first_votes = first_votes or {}
        self.first_victim = first_victim

    def complete(self, request):
        prompt = request.user_prompt
        player_id = int(re.search(r"^You are: P(\d+)", prompt, re.MULTILINE)[1])
        alive = [int(pid) for pid in re.findall(r"P(\d+)", re.search(
            r"^Alive players: (.*)", prompt, re.MULTILINE,
        )[1])]
        targets = [pid for pid in alive if pid != player_id]
        instructions = prompt.split("=== INSTRUCTIONS ===\n", 1)[1]
        response = {
            "thought": "Private AI reasoning",
            "beliefs": {
                "wolf_probabilities": {str(pid): 0.3 for pid in targets},
                "estimated_suspicion_of_me": {str(pid): 0.3 for pid in targets},
                "intended_vote": None,
                "vote_confidence": 0.5,
                "most_influential_recent_speaker": None,
            },
        }
        if instructions.startswith("CURRENT PHASE: Night - Wolf Chat"):
            response["say"] = {"werewolf": "Private wolf message"}
        elif instructions.startswith("CURRENT PHASE: Night - Wolf Kill Vote"):
            victims = [pid for pid in targets if pid not in (0, 1)]
            target = self.first_victim if self.first_victim in victims else victims[-1]
            response["action"] = {"kill_target": target}
        elif instructions.startswith("CURRENT PHASE: Night - Seer Divine"):
            response["action"] = {"divine_target": targets[0]}
        elif instructions.startswith("CURRENT PHASE: Day - Discussion"):
            response["say"] = {"public": "Let's compare evidence."}
        elif instructions.startswith("CURRENT PHASE: Day - Runoff Vote"):
            candidates = [int(pid) for pid in re.findall(r"P(\d+)", re.search(
                r"^You may ONLY vote for one of these candidates: (.*)", instructions, re.MULTILINE,
            )[1])]
            response["action"] = {"vote_target": next(pid for pid in candidates if pid != player_id)}
        elif re.search(r"^Phase: day_vote$", prompt, re.MULTILINE):
            target = self.first_votes.get(player_id, targets[0])
            response["action"] = {"vote_target": target if target in targets else targets[0]}
        self.enqueue(success_result(response))
        return super().complete(request)


class HumanEngineTests(unittest.TestCase):
    def test_explicit_ai_only_mode_keeps_seeded_roles_and_phase_trace(self):
        traces = []
        with tempfile.TemporaryDirectory() as workdir:
            for options in ({}, {"human_player": False, "human_player_id": 0}):
                provider = FakeProvider(default=success_result({"thought": "AI turn"}))
                with mock.patch("werewolf.engine.game.random.SystemRandom") as private_rng:
                    engine = GameEngine(
                        n_players=5, n_wolves=1, seed=23, output_dir=workdir,
                        provider=provider, transcript_enabled=False, **options,
                    )
                    self.addCleanup(engine.close)
                    private_rng.assert_not_called()
                ordered = list(range(5))
                rng = random.Random(23)
                rng.shuffle(ordered)
                self.assertEqual(engine.state.get_wolf_ids(), ordered[:1])
                self.assertEqual(engine.state.get_seer().id, ordered[1])
                self.assertEqual(engine.rng.getstate(), rng.getstate())
                trace = []
                while engine.state.winner is None:
                    result = engine.run_next_phase()
                    self.assertNotIn("pending_action", result)
                    trace.extend({
                        k: v for k, v in event.items() if k not in {"t", "source_call_id"}
                    } for event in result["phase_events"])
                state = engine.get_state_dict()
                self.assertNotIn("human_player_id", state)
                self.assertNotIn("human_player_id", state["settings"])
                self.assertEqual(state["events"], engine.state.events)
                self.assertIn("thought", {event["type"] for event in trace})
                traces.append((
                    engine.state.winner, engine.rng.getstate(),
                    [{**event, "payload": {
                        k: v for k, v in event["payload"].items() if k != "vote_source_call_ids"
                    }} for event in trace],
                ))
        self.assertEqual(*traces)

    def test_human_can_receive_every_role_across_seeds(self):
        roles = set()
        with tempfile.TemporaryDirectory() as workdir:
            for seed in range(20):
                with mock.patch(
                    "werewolf.engine.game.random.SystemRandom",
                    return_value=random.Random(f"roles:{seed}"),
                ):
                    engine = GameEngine(
                        seed=seed, human_player=True, output_dir=workdir,
                        provider=FakeProvider(), transcript_enabled=False,
                    )
                with open(engine.logger.filepath, encoding="utf-8") as log:
                    config = json.loads(log.readline())
                self.assertEqual(config["human_player_id"], engine.human_player_id)
                self.assertEqual(engine.state.settings["human_player_id"], engine.human_player_id)
                roles.add(engine.players[engine.human_player_id].role)
                engine.close()
        self.assertEqual(roles, {"werewolf", "seer", "villager"})


@unittest.skipUnless(
    importlib.util.find_spec("flask") and importlib.util.find_spec("dotenv"),
    "Flask and python-dotenv are required for web API tests",
)
class HumanApiTests(unittest.TestCase):
    def setUp(self):
        with mock.patch("dotenv.load_dotenv"):
            self.web = importlib.import_module("werewolf.web.app")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        repository = mock.patch.object(self.web, "game_repository", GameRepository(self.tmp.name))
        repository.start()
        self.addCleanup(repository.stop)
        self.addCleanup(self.close_game)
        self.client = self.web.app.test_client()

    def close_game(self):
        if self.web.game_engine is not None:
            self.web.game_engine.close()
        self.web.game_engine = None

    def start_game(self, human_id, provider):
        seed = next(seed for seed in range(100) if random.Random(seed).randrange(6) == human_id)
        role_rng = mock.Mock()
        with (
            mock.patch(
                "werewolf.web.services.GameEngine",
                side_effect=lambda **args: GameEngine(**args, output_dir=self.tmp.name),
            ),
            mock.patch("werewolf.engine.game.random.SystemRandom", return_value=role_rng),
            mock.patch(
                "werewolf.web.services.build_provider",
                return_value=ProviderBuildResult(provider, ProviderBuildStatus.READY),
            ),
        ):
            response = self.client.post("/api/new", json={"human_player": True, "n_players": 6, "seed": seed})
        self.assertEqual(response.status_code, 200, response.json)
        self.assertNotIn("report", response.json["links"])
        self.assertEqual(response.json["game"]["human_player_id"], human_id)
        return response.json["game"]

    def assert_player_view(self, game, result=None):
        engine = self.web.game_engine
        human = engine.players[game["human_player_id"]]
        channels = {"public", {"werewolf": "werewolf", "seer": "seer_private"}.get(human.role)}
        events = json.loads(json.dumps(engine.state.events))
        if game["winner"] is not None:
            self.assertEqual(game["events"], events)
            self.assertTrue(all(p["role"] != "unknown" for p in game["players"]))
            return
        for player in game["players"]:
            original = engine.players[player["id"]]
            visible = (
                not original.alive or original.id == human.id
                or (original.role == human.role == "werewolf")
            )
            self.assertEqual(player["role"], original.role if visible else "unknown")
            self.assertEqual(player["team"], original.team if visible else "unknown")
        self.assertEqual(game["events"], [e for e in events if e["channel"] in channels])
        self.assertFalse(game["observed_resolved_models"])
        if result:
            self.assertTrue(all(e["channel"] in channels for e in result["phase_events"]))
            self.assertEqual(result["pending_action"], game["pending_action"])
            self.assertEqual(result["waiting_for_human"], game["waiting_for_human"])

    def play(self, game, *, stream=False):
        actions = []
        for _ in range(150):
            self.assert_player_view(game)
            pending = game["pending_action"]
            if game["winner"] is not None:
                return game, actions
            if pending:
                actions.append(pending)
                kind = pending["action_type"]
                payload = {"action_type": kind}
                if kind in {"wolf_chat", "speak_public"}:
                    payload["message"] = "x" * (pending["max_chars"] + 25)
                else:
                    targets = pending["valid_targets"]
                    self.assertNotIn(game["human_player_id"], targets)
                    payload["target_id"] = 5 if kind == "choose_wolf_kill" and 5 in targets else targets[0]
                self.assertEqual(self.client.post("/api/advance").status_code, 400)
                response = self.client.post("/api/human-action/stream" if stream else "/api/human-action", json=payload)
            else:
                response = self.client.post("/api/advance/stream" if stream else "/api/advance")
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True) if not stream else None)
            data = self.assert_stream_phase(game, response) if stream else response.json
            game, result = data["game"], data["result"]
            self.assert_player_view(game, result)
            self.assertEqual(game, self.client.get("/api/state").json["game"])
        self.fail("Game did not finish")

    @staticmethod
    def stream_frames(response):
        for chunk in response.response:
            for line in chunk.splitlines():
                if line.startswith(b"data: "):
                    yield json.loads(line[6:])

    def assert_stream_phase(self, game, response):
        self.assertEqual(response.mimetype, "text/event-stream")
        self.assertEqual(response.headers["Cache-Control"], "no-cache")
        self.assertEqual(response.headers["X-Accel-Buffering"], "no")
        with response:
            frames = list(self.stream_frames(response))
        final = frames[-1]
        self.assertEqual(final["type"], "complete", frames)
        human_id = game["human_player_id"]
        role = game["players"][human_id]["role"]
        channels = {"public"}
        if role == "werewolf":
            channels.add("werewolf")
        elif role == "seer":
            channels.add("seer_private")
        seen_events = []
        thinking_since_event = None
        for frame in frames[:-1]:
            if frame["type"] == "event":
                event = frame["event"]
                seen_events.append(event)
                self.assertIn(event["channel"], channels)
                if event["type"] == "message" and event["speaker_id"] != human_id:
                    self.assertIsNotNone(thinking_since_event)
                    self.assertEqual(thinking_since_event, event["speaker_id"])
                thinking_since_event = None
            else:
                self.assertEqual(frame["type"], "thinking", frame)
                phase, player_id = frame["phase"], frame["player_id"]
                if phase == "day_assess" or phase == "night_seer" or (
                    phase in {"night_wolf_chat", "night_wolf_kill"} and role != "werewolf"
                ):
                    self.assertIsNone(player_id, frame)
                else:
                    self.assertIsInstance(player_id, int)
                    self.assertNotEqual(player_id, human_id)
                    if phase.startswith("night"):
                        self.assertEqual(game["players"][player_id]["role"], "werewolf")
                thinking_since_event = player_id
        self.assertEqual(seen_events, [
            e for e in final["result"]["phase_events"] if e["channel"] in channels
        ])
        return final

    def test_streams_an_event_and_the_next_thinking_status_while_the_ai_is_blocked(self):
        entered, release = Event(), Event()

        class WaitingProvider(GameProvider):
            def complete(self, request):
                entered.set()
                if not release.wait(timeout=10):
                    raise RuntimeError("Timed out waiting for the live response assertion")
                return super().complete(request)

        game = self.start_game(0, WaitingProvider())
        data = self.assert_stream_phase(game, self.client.post("/api/advance/stream"))
        self.assertEqual(data["game"]["pending_action"]["action_type"], "wolf_chat")
        with self.client.post(
            "/api/human-action/stream", json={"action_type": "wolf_chat", "message": "Let's make a plan."},
        ) as response:
            frames = self.stream_frames(response)
            try:
                frame = next(frames)
                self.assertEqual(frame["type"], "event")
                self.assertEqual(frame["event"]["payload"]["text"], "Let's make a plan.")
                frame = next(frames)
                self.assertEqual(frame["type"], "thinking")
                self.assertEqual(frame["player_id"], 1)
                self.assertTrue(entered.wait(timeout=5))
            finally:
                release.set()
            message, final = list(frames)
            self.assertEqual(message["event"]["payload"]["text"], "Private wolf message")
            self.assertEqual(final["type"], "complete")

    def test_streaming_playthrough_keeps_night_identities_hidden(self):
        for human_id in (3, 0, 2):
            with self.subTest(human_id=human_id):
                provider = GameProvider(first_votes={0: 1, 1: 0, 2: 1, 4: 2} if human_id == 3 else None)
                game, actions = self.play(self.start_game(human_id, provider), stream=True)
                self.assertIn(game["winner"], {"wolf", "village"})
                kinds = {action["action_type"] for action in actions}
                self.assertTrue({"speak_public", "vote"} <= kinds)
                self.assertIn({3: "runoff_vote", 0: "choose_wolf_kill", 2: "seer_divine"}[human_id], kinds)

    def test_stream_errors_do_not_consume_a_pending_turn(self):
        game = self.start_game(0, GameProvider())
        pending = self.assert_stream_phase(game, self.client.post("/api/advance/stream"))["game"]
        for endpoint, params in (
            ("/api/advance/stream", {}),
            ("/api/human-action/stream", {"json": []}),
            ("/api/human-action/stream", {"json": {"action_type": "wolf_chat", "message": ""}}),
        ):
            with self.subTest(endpoint=endpoint, params=params):
                with self.client.post(endpoint, **params) as response:
                    frames = list(self.stream_frames(response))
                    self.assertEqual([f["type"] for f in frames], ["error"])
                    self.assertTrue(frames[0]["error"])
                self.assertEqual(self.client.get("/api/state").json["game"], pending)

    def test_vote_that_ends_human_game_immediately_unlocks_completed_report(self):
        human_id = 3
        provider = GameProvider(first_votes={pid: human_id for pid in (0, 1, 2, 4)})
        game = self.start_game(human_id, provider)
        game_id = game["game_id"]
        report_page = f"/games/{game_id}"
        report_api = f"/api{report_page}/report"

        self.assertEqual(self.client.get("/api/games").json["games"][0]["display_status"], "active")
        self.assertEqual(self.client.get(report_api).status_code, 403)
        self.assertNotIn("report", self.client.get("/api/state").json["links"])

        for _ in range(12):
            pending = game["pending_action"]
            if pending and pending["action_type"] == "vote":
                break
            if pending:
                self.assertEqual(pending["action_type"], "speak_public")
                response = self.client.post("/api/human-action/stream", json={
                    "action_type": "speak_public", "message": "I have no evidence yet.",
                })
            else:
                response = self.client.post("/api/advance/stream")
            game = self.assert_stream_phase(game, response)["game"]
        else:
            self.fail("The human did not reach the vote")

        response = self.client.post("/api/human-action/stream", json={
            "action_type": "vote", "target_id": pending["valid_targets"][0],
        })
        completed = self.assert_stream_phase(game, response)
        self.assertTrue(completed["result"]["done"])
        self.assertFalse(completed["game"]["players"][human_id]["alive"])
        self.assertTrue(any(
            event["type"] == "elimination" and event["payload"]["eliminated_id"] == human_id
            for event in completed["result"]["phase_events"]
        ))
        self.assertTrue(self.web.game_engine.logger.file.closed)
        self.assertEqual(completed["links"]["report"], report_page)
        self.assertEqual(self.client.get("/api/state").json["links"]["report"], report_page)
        history = self.client.get("/api/games").json["games"][0]
        self.assertEqual(history["game_id"], game_id)
        self.assertEqual(history["display_status"], "completed")
        self.assertEqual(history["completion_status"], "completed")
        response = self.client.get(report_api)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["overview"]["display_status"], "completed")
        self.assertEqual(response.json["overview"]["completion_status"], "completed")
        self.assertEqual(self.client.get(report_page).status_code, 200)

    def test_playthrough_as_villager_werewolf_and_seer(self):
        for human_id, role in ((3, "villager"), (0, "werewolf"), (2, "seer")):
            with self.subTest(role=role):
                provider = GameProvider(first_votes={0: 1, 1: 0, 2: 1, 4: 2} if human_id == 3 else None)
                game = self.start_game(human_id, provider)
                game_id = game["game_id"]
                self.assertEqual(game["players"][human_id]["role"], role)
                self.assertEqual(self.client.get(f"/api/games/{game_id}/raw").status_code, 403)
                self.assertEqual(self.client.get(f"/api/games/{game_id}/report?include_private=true").status_code, 403)
                self.assertEqual(self.client.get("/api/usage").status_code, 403)
                game, actions = self.play(game)
                kinds = [p["action_type"] for p in actions]
                self.assertGreaterEqual(kinds.count("speak_public"), 2)
                self.assertIn("vote", kinds)
                for kind in ({"wolf_chat", "choose_wolf_kill", "seer_divine", "runoff_vote"}):
                    if kind == "runoff_vote" and human_id != 3:
                        continue
                    self.assertEqual(kind in kinds, kind in {
                        0: {"wolf_chat", "choose_wolf_kill"},
                        2: {"seer_divine"},
                        3: {"runoff_vote"},
                    }[human_id])
                self.assertTrue({"thought", "belief_snapshot", "divine_result", "kill"}.issubset(
                    {e["type"] for e in game["events"]}
                ))
                self.assertTrue(any(e["channel"] == "werewolf" for e in game["events"]))
                self.assertFalse(any(
                    e["speaker_id"] == human_id and e["type"] in {"belief_snapshot", "thought"}
                    for e in game["events"]
                ))
                self.assertTrue(all(
                    f"You are: P{human_id} (" not in request.user_prompt for request in provider.requests
                ))
                speeches = [e for e in game["events"] if e["speaker_id"] == human_id and e["type"] == "message"]
                for event in speeches:
                    limit = WOLF_MESSAGE_MAX_CHARS if event["channel"] == "werewolf" else PUBLIC_MESSAGE_MAX_CHARS
                    self.assertEqual(len(event["payload"]["text"]), limit)
                    self.assertEqual(event["payload"]["truncated_from"], limit + 25)
                self.assertEqual(self.client.get(f"/api/games/{game_id}/report?include_private=true").status_code, 200)
                with self.client.get(f"/api/games/{game_id}/raw") as raw:
                    self.assertEqual(raw.status_code, 200)

    def test_dead_human_keeps_spectating_without_turns(self):
        game = self.start_game(3, GameProvider(first_victim=3))
        game, actions = self.play(game)
        self.assertFalse(actions)
        self.assertFalse(game["players"][3]["alive"])

    def test_invalid_actions_do_not_consume_the_pending_turn(self):
        self.assertEqual(self.client.post("/api/human-action", json={}).status_code, 400)
        self.assertEqual(self.client.post("/api/new", json={"human_player": "true"}).status_code, 400)
        self.start_game(0, GameProvider())
        self.assertEqual(self.client.post("/api/human-action", json={}).status_code, 400)
        pending_chat = self.client.post("/api/advance").json["game"]
        for body in ([], {}, {"action_type": "wolf_chat", "message": " "},
                     {"action_type": "wolf_chat", "message": {"text": "invalid"}}):
            self.assertEqual(self.client.post("/api/human-action", json=body).status_code, 400)
            self.assertEqual(self.client.get("/api/state").json["game"], pending_chat)
        skipped = self.client.post("/api/human-action", json={"action_type": "wolf_chat", "skip": True})
        self.assertEqual(skipped.status_code, 200)
        self.assertFalse(any(e["speaker_id"] == 0 for e in skipped.json["game"]["events"]))
        pending_kill = self.client.post("/api/advance").json["game"]
        for target in (None, True, "2", 0, 1, 99):
            response = self.client.post("/api/human-action", json={
                "action_type": "choose_wolf_kill", "target_id": target,
            })
            self.assertEqual(response.status_code, 400)
            self.assertEqual(self.client.get("/api/state").json["game"], pending_kill)

    def test_abandoned_game_logs_stay_locked(self):
        game = self.start_game(3, GameProvider())
        path = Path(self.tmp.name, f"{game['game_id']}.jsonl")
        self.assertTrue(path.exists())
        self.start_game(0, GameProvider())
        self.assertEqual(self.client.get(f"/api/games/{game['game_id']}/raw").status_code, 403)
        self.assertEqual(self.client.get(f"/api/games/{game['game_id']}/report").status_code, 403)
