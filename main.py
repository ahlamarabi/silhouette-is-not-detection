"""Run the implemented part of the study end to end.

    python main.py            # data check -> E0 -> E1 (NAT + DED, seed 0)
    python main.py --pilot    # same, E1 on a 10 % pilot

E8 (alert triage) and its figures: python -m scripts.run_e8 ; python -m scripts.figures_e8
"""
import sys

from scripts import get_data, run_e0, run_e1


def main() -> None:
    pilot = "--pilot" in sys.argv
    get_data.main([])
    run_e0.main([])
    run_e1.main(["--pilot", "0.1"] if pilot else [])


if __name__ == "__main__":
    main()
