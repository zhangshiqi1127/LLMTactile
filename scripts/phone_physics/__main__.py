"""从本机 LeRobot 遥操作记录辨识仿真参数。"""

import argparse
import sys
from pathlib import Path

from .harness import run
from .records import RECORD, scan


def main():
    parser = argparse.ArgumentParser(prog="./identify_physics", description=__doc__)
    if sys.argv[1:2] in (["friction"], ["press"], ["phone19"], ["captures"]):
        if sys.argv[1] == "captures":
            from .capture_batch import main as dedicated
        elif sys.argv[1] == "phone19":
            from .phone19 import main as dedicated
        elif sys.argv[1] == "press":
            from .press import main as dedicated
        else:
            from .friction import main as dedicated

        try:
            dedicated(sys.argv[2:])
        except (ValueError, TypeError, KeyError, OSError) as error:
            parser.error(str(error))
        return
    parser.add_argument(
        "name",
        help="物体名，scan 扫描记录，batch 批量估计，contact 柔性指腹回放，joint 联合辨识，behavior 交互回放优化，calibrate 复核与受控标定，friction 专项摩擦分析，press 专项按压分析，phone19 汇总 19 件实物，captures 对新批次做摩擦和按压辨识",
    )
    parser.add_argument("--mesh", type=Path, help="指定重建输出目录")
    parser.add_argument(
        "--validate", type=Path, help="冻结的开发结果目录。仅使用标为 validation 的记录"
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="用 Genesis 回放双指抬升，并做网格质量与重力检查",
    )
    parser.add_argument("--jobs", type=int, default=2, help="batch 并行进程数，默认 2")
    parser.add_argument(
        "--with-validation",
        action="store_true",
        help="batch 完成开发后冻结，再单独运行验证物体",
    )
    parser.add_argument(
        "--from-batch",
        type=Path,
        help="contact、joint 或 behavior 使用的已完成批次目录",
    )
    parser.add_argument(
        "--from-contact",
        type=Path,
        help="joint / behavior 可选指定同源 contact 标定目录",
    )
    parser.add_argument(
        "--media", action="store_true", help="behavior 生成真机与两组仿真的同步视频"
    )
    parser.add_argument("--from-joint", type=Path, help="calibrate 复核指定 joint 结果")
    parser.add_argument(
        "--from-behavior", type=Path, help="calibrate 附带同源抓取回放结果"
    )
    parser.add_argument(
        "--trials", type=Path, help="calibrate 单独处理一份受控实验 trials.json"
    )
    parser.add_argument(
        "--init", metavar="物体名", help="calibrate 生成标定模板，不覆盖已有标定"
    )
    args = parser.parse_args()
    try:
        if args.name == "calibrate":
            if args.init is not None:
                if any(
                    [
                        args.trials,
                        args.from_batch,
                        args.from_contact,
                        args.from_joint,
                        args.from_behavior,
                        args.validate,
                        args.mesh,
                        args.native,
                        args.media,
                        args.with_validation,
                    ]
                ):
                    parser.error("calibrate --init 物体名 需单独使用")
                from .material_trials import template
                from .records import INBOX, resolve

                print(template(INBOX / resolve(args.init)))
                return
            if (
                sum(bool(x) for x in [args.trials, args.from_joint, args.from_batch])
                != 1
                or args.mesh
                or args.validate
                or args.media
                or args.native
                or (not args.from_batch and (args.from_contact or args.with_validation))
                or (args.trials and args.from_behavior)
            ):
                parser.error(
                    "calibrate 选择 --from-joint 或 --from-batch 或单独 --trials"
                )
            from .calibrate import run as calibrate

            source = args.from_joint
            if args.from_batch:
                from .joint import run_joint

                source = run_joint(
                    args.from_batch, args.from_contact, args.with_validation, args.jobs
                )
            out = calibrate(source, args.from_behavior, args.trials)
            print((out / "index.html").as_uri())
            return
        if (
            args.trials
            or args.from_joint
            or args.from_behavior
            or args.init is not None
        ):
            parser.error(
                "--from-joint、--from-behavior、--trials、--init 仅限 calibrate"
            )
        if args.name == "behavior":
            if not args.from_batch or args.mesh or args.validate:
                parser.error(
                    "behavior 需要 --from-batch，按需加 --from-contact --with-validation --native --jobs --media"
                )
            from .behavior import run_behavior

            out = run_behavior(
                args.from_batch,
                args.from_contact,
                args.with_validation,
                args.jobs,
                args.native,
                args.media,
            )
            print((out / "index.html").as_uri())
            return
        if args.media:
            parser.error("--media 只用于 behavior")
        if args.name == "joint":
            if not args.from_batch or args.mesh or args.validate or args.native:
                parser.error(
                    "joint 需要 --from-batch，按需加 --from-contact --with-validation --jobs"
                )
            from .joint import run_joint

            out = run_joint(
                args.from_batch, args.from_contact, args.with_validation, args.jobs
            )
            print((out / "index.html").as_uri())
            return
        if args.from_contact:
            parser.error("--from-contact 仅用于 joint 或 behavior")
        if args.name == "contact":
            if args.mesh or args.validate or not args.from_batch:
                parser.error(
                    "contact 请用 --from-batch 指定源批次，按需加 --native --with-validation"
                )
            from .contact import run_contact

            out = run_contact(args.from_batch, args.native, args.with_validation)
            print((out / "index.html").as_uri())
            return
        if args.from_batch:
            parser.error("--from-batch 仅用于 contact 或 joint")
        if args.name == "batch":
            if args.mesh or args.validate:
                parser.error("batch 使用各物体的最新网格，验证请用 --with-validation")
            from .batch import batch

            batch(args.jobs, args.native, args.with_validation)
            return
        if args.with_validation:
            parser.error("--with-validation 仅用于 batch")
        if args.name == "scan":
            labels, catalog = scan()
            for ds, (data, _) in catalog.items():
                print(
                    ds,
                    "  ".join(
                        f"{r['episode']}  {r['name'] or '待填'} ({r['split']})"
                        for r in labels[ds]
                        if r["episode"] in data
                    ),
                )
            print(RECORD / "episodes.json")
            return
        out = run(args.name, args.mesh, args.validate, native=args.native)
        if args.native and (out / "genesis.json").exists():
            from .native import smoke

            smoke(out)
        print((out / "index.html").as_uri())
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
