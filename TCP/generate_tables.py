#!/usr/bin/env python3
"""
Generate all analysis tables in one run:
- Submodular objectives comparison table
- RQ3.1: TCP effectiveness (APFD comparison with FAST)
- RQ3.2: TCP efficiency (prioritization time comparison)
"""

from generate_rq1_table import generate_rq1_table
from generate_rq3_table import generate_rq3_table
from generate_rq3_time_table import generate_rq3_time_table

if __name__ == "__main__":
    generate_rq1_table()
    generate_rq3_table()
    generate_rq3_time_table()
