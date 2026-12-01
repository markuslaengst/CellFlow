#!/usr/bin/env python
"""Train and evaluate the flow-matching variants of a scenario configuration and write all results.

The results directory is what the notebooks load (``cellflow.experiments.load_results``); the
notebooks themselves do not train. See ``cellflow/experiments/_config.py`` for every option.

Examples
--------
Results of ``docs/notebooks/riemannian_eb_scenarios_3d_fixed_gaussian.ipynb``::

    python scripts/run_scenario_comparison.py scripts/configs/eb_scenarios_3d_fixed_gaussian.yaml

The same comparison with the variable-Gaussian kernel (a configuration that extends the first)::

    python scripts/run_scenario_comparison.py scripts/configs/eb_scenarios_3d_variable_gaussian.yaml

Variants without a new file: ``--set`` takes dotted keys with YAML values, ``--views`` and
``--variants`` select by name, ``--output`` writes elsewhere::

    python scripts/run_scenario_comparison.py scripts/configs/eb_scenarios_3d_fixed_gaussian.yaml \\
        --views "3 PCs" --variants "RFM + biharmonic OT" "FM + Euclidean OT" \\
        --set ot.epsilon=0.1 --set training.num_iterations=5000 --set graph.kernel.density_k=32 \\
        --set "variants.0.rfm={loss_mode: trajectory}" --output results/eb_pca_trajectory_loss

On the cluster, ``scripts/run_scenario_comparison.sbatch`` runs this script in the container on a GPU node.
"""

import argparse
import logging
import os
import shlex
import sys
import warnings


def parse_args(argv=None):
    """Command-line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], epilog=__doc__.split("Examples\n--------\n", 1)[1],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("config", help="YAML configuration")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a configuration value: dotted key, YAML value (repeatable)")
    parser.add_argument("--views", nargs="+", metavar="NAME", help="only these views")
    parser.add_argument("--variants", nargs="+", metavar="NAME", help="only these variants")
    parser.add_argument("--output", help="results directory (instead of output.dir; relative to the working directory)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing results in the results directory")
    parser.add_argument("--no-params", action="store_true", help="do not save the trained parameters")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved configuration and exit")
    parser.add_argument("--log-level", default="INFO", help="logging level (default: INFO)")
    return parser.parse_args(argv)


def main(argv=None):
    """Run the comparison and print the summary."""
    args = parse_args(argv)
    os.environ.setdefault("TQDM_DISABLE", "1")  # no per-iteration progress bars in the log
    warnings.simplefilter("ignore", FutureWarning)
    logging.basicConfig(level=args.log_level.upper(), stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import pandas as pd
    import yaml

    from cellflow.experiments import config_to_dict, load_config, run_scenario_comparison

    config = load_config(args.config, args.overrides, views=args.views, variants=args.variants)
    if args.output:
        config.output.dir = os.path.abspath(args.output)
    if args.overwrite:
        config.output.overwrite = True
    if args.no_params:
        config.output.save_params = False
    if args.dry_run:
        yaml.safe_dump(config_to_dict(config), sys.stdout, sort_keys=False)
        return 0

    provenance = {"config_file": os.path.abspath(args.config),
                  "command": shlex.join([os.path.basename(sys.argv[0]), *(sys.argv[1:] if argv is None else argv)])}
    results = run_scenario_comparison(config, provenance=provenance)
    if "summary" in results.tables:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(results.tables["summary"].round(4))
    for name, reason in results.meta["dropped_views"].items():
        print(f"{name}: not fitted ({reason})")
    print(f"Results: {config.output.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
