#!/usr/bin/env python3
"""
Generate all RQ tables (RQ1, RQ3 APFD, RQ3 prioritization time) in one run.
"""

from generate_rq1_table import generate_rq1_table
from generate_rq3_table import generate_rq3_table
from generate_rq3_time_table import generate_rq3_time_table

if __name__ == "__main__":
    generate_rq1_table()
    generate_rq3_table()
    generate_rq3_time_table()
