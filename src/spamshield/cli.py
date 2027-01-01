"""Local command line entry point."""

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .local import clean_generated, synthetic, write_result
from .settings import configuration


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spamshield")
    parser.add_argument("--config", type=Path, default=Path("configs/runtime.toml"))
    commands = parser.add_subparsers(dest="action", required=True)
    doctor = commands.add_parser("doctor")
    doctor.add_argument("--device", choices=("cpu", "cuda"), required=True)
    commands.add_parser("smoke")
    commands.add_parser("clean-generated")
    commands.add_parser("verify-storage")
    commands.add_parser("freeze")
    final = commands.add_parser("evaluate")
    final.add_argument("--repeat", action="store_true")
    commands.add_parser("export-final")
    commands.add_parser("verify-public")
    reports = commands.add_parser("verify-report")
    reports.add_argument("--all", action="store_true", required=True)
    commands.add_parser("notebook")
    hosted = commands.add_parser("verify-notebook")
    hosted.add_argument("--folder", type=Path, required=True)
    hosted.add_argument("--sha256", required=True, help="Manifest digest printed by the notebook")
    hosted.add_argument("--origin", choices=("local", "kaggle"), default="local")
    commands.add_parser("tracking")
    commands.add_parser("classical")
    commands.add_parser("calibrate")
    commands.add_parser("active")
    commands.add_parser("stress")
    commands.add_parser("onnx")
    api = commands.add_parser("api")
    api.add_argument("--port", type=int, default=8000)
    commands.add_parser("registry")
    commands.add_parser("benchmark")
    commands.add_parser("models")
    commands.add_parser("predict")
    xlm = commands.add_parser("xlm")
    xlm.add_argument("--mode", choices=["english", "pooled", "compare"], required=True)
    xlm.add_argument("--download", action="store_true")
    xlm.add_argument("--resume", action="store_true")
    roberta = commands.add_parser("roberta")
    roberta.add_argument("--download", action="store_true")
    roberta.add_argument("--resume", action="store_true")
    distilled = commands.add_parser("distill")
    distilled.add_argument("--download", action="store_true")
    distilled.add_argument("--resume", action="store_true")
    student = commands.add_parser("student")
    student.add_argument("--task", choices=["sms", "email"], required=True)
    student.add_argument("--download", action="store_true")
    student.add_argument("--resume", action="store_true")
    bert = commands.add_parser("teacher")
    bert.add_argument("--download", action="store_true")
    bert.add_argument("--resume", action="store_true")
    mini = commands.add_parser("minilm")
    mini.add_argument("--download", action="store_true")
    lengths = commands.add_parser("lengths")
    lengths.add_argument("--download", action="store_true")
    engine = commands.add_parser("engine")
    engine.add_argument("--task", choices=["sms", "email", "toxicity"], default="sms")
    engine.add_argument("--profile", choices=["pilot", "research"], required=True)
    engine.add_argument("--epochs", type=int, choices=[1, 2, 3], default=2)
    engine.add_argument("--attempt", choices=["control", "restart"], default="control")
    engine.add_argument("--resume", action="store_true")
    engine.add_argument("--download", action="store_true")
    tune = commands.add_parser("tune")
    tune.add_argument("--task", choices=["sms", "email", "toxicity"])
    tune.add_argument(
        "--stop-after", type=int, help="Checkpoint after this many additional trials per task"
    )
    sms = commands.add_parser("ingest-sms")
    sms.add_argument("--local", type=Path, help="Directory containing uci.zip and india.zip")
    mail = commands.add_parser("ingest-email")
    mail.add_argument(
        "--local", type=Path, help="Directory containing the 14 original mail archives"
    )
    toxicity = commands.add_parser("ingest-toxicity")
    toxicity.add_argument(
        "--local",
        type=Path,
        help="Directory with toxicity.json, three Parquet files and the official external CSV",
    )
    for action in ("data", "audit", "audit-splits"):
        commands.add_parser(action)
    args = parser.parse_args(argv)
    try:
        if args.action == "clean-generated":
            print(json.dumps({"removed": clean_generated(Path.cwd())}))
            return 0
        settings = configuration(args.config)
        if args.action == "freeze":
            from .freeze import LOCK
            from .freeze import prepare as prepare_freeze
            from .records import sha

            lock = prepare_freeze(settings, create=True)
            print(lock["created"], sha(LOCK))
            return 0
        if args.action == "evaluate":
            from .evaluation import evaluate_all

            evaluate_all(settings, args.repeat)
            return 0
        if args.action in {"verify-report", "verify-public", "export-final"}:
            from .reporting import command

            command(args.action)
            return 0
        if args.action in {"notebook", "verify-notebook"}:
            from .notebook import execute, verify

            result_notebook = (
                execute(settings)
                if args.action == "notebook"
                else verify(args.folder, args.sha256, settings, origin=args.origin)
            )
            print(json.dumps(result_notebook))
            return 0
        if args.action == "api":
            from .api import serve as serve_api

            serve_api(settings, args.port)
            return 0
        if args.action == "benchmark":
            from .benchmark import benchmark

            benchmark(settings)
            return 0
        if args.action == "registry":
            from .registry import prepare

            prepare(settings)
            return 0
        if args.action in {"models", "predict"}:
            from .inference import cli

            return cli(settings, args.action)
        if args.action == "onnx":
            from .onnx_study import run_all as run_onnx

            run_onnx(settings)
            return 0
        if args.action == "stress":
            from .stress import stress

            stress(settings)
            return 0
        if args.action == "active":
            from .learning_curves import active_learning

            active_learning(settings)
            return 0
        if args.action == "xlm":
            from .multilingual import compare, train_xlm

            result_xlm = (
                compare(settings)
                if args.mode == "compare"
                else train_xlm(settings, args.mode, args.resume, args.download)
            )
            print(json.dumps(result_xlm))
            return 0
        if args.action == "roberta":
            from .roberta import roberta as run_roberta

            print(json.dumps(run_roberta(settings, args.resume, args.download)))
            return 0
        if args.action == "distill":
            from .distillation import distill

            print(json.dumps(distill(settings, args.resume, args.download)))
            return 0
        if args.action == "student":
            from .finetune import student as supervised

            print(json.dumps(supervised(settings, args.task, args.resume, args.download)))
            return 0
        if args.action == "teacher":
            from .finetune import teacher

            print(json.dumps(teacher(settings, args.resume, args.download)))
            return 0
        if args.action == "minilm":
            from .minilm import run_all as run_minilm

            run_minilm(settings, args.download)
            return 0
        if args.action == "lengths":
            from .lengths import measure

            measure(settings, args.download)
            return 0
        if args.action == "engine":
            from .training import experiment

            print(
                json.dumps(
                    experiment(
                        settings,
                        args.task,
                        args.profile,
                        args.epochs,
                        args.attempt,
                        args.resume,
                        args.download,
                    )
                )
            )
            return 0
        if args.action == "tune":
            from .search import run_search

            run_search(settings.seed, args.task, args.stop_after)
            return 0
        if args.action == "calibrate":
            from .decisions import run_all as run_calibration

            run_calibration(settings)
            return 0
        if args.action == "classical":
            from .classic import run_all

            run_all(settings)
            return 0
        if args.action in {"data", "audit", "audit-splits"}:
            from .splits import audit

            print(json.dumps(audit(settings, args.action), sort_keys=True))
            return 0
        if args.action == "ingest-toxicity":
            from .toxicity import ingest as ingest_toxicity

            print(json.dumps(ingest_toxicity(settings, args.local), sort_keys=True))
            return 0
        if args.action == "ingest-email":
            from .mail import ingest as ingest_mail

            print(json.dumps(ingest_mail(settings, args.local), sort_keys=True))
            return 0
        if args.action == "ingest-sms":
            from .sms import ingest

            print(json.dumps(ingest(settings, args.local), sort_keys=True))
            return 0
        if args.action in {"verify-storage", "tracking"}:
            from .tracking import serve, verify_stack

            if args.action == "tracking":
                serve()
            else:
                print(json.dumps(verify_stack(settings), sort_keys=True))
            return 0
        from .diagnostics import probe

        if args.action == "doctor":
            print(json.dumps(probe(args.device, settings), sort_keys=True))
        elif args.action == "smoke":
            probe("cpu", settings)
            result = synthetic(settings)
            write_result(Path.cwd(), result)
            print(result.decode().strip())
        return 0
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        if args.action in {"notebook", "verify-notebook"}:
            print(f"Notebook verification failed ({type(error).__name__})", file=sys.stderr)
            return 1
        if args.action in {"data", "audit", "audit-splits", "evaluate"}:
            print(f"Partition verification failed ({type(error).__name__})", file=sys.stderr)
            return 1
        if args.action.startswith("ingest-") and not isinstance(error, RuntimeError):
            print("Import failed. Check source files, digests and schema.", file=sys.stderr)
            return 1
        print(f"Check failed ({type(error).__name__}): {error}", file=sys.stderr)
        return 1
