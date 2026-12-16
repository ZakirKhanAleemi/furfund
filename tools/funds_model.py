"""Funds raised vs running cost per 1,000 monthly active users, with every assumption stated.

All rates below are ASSUMPTIONS for the writeup's scenario table, not measurements.
Change them on the command line, e.g.  python funds_model.py --unlock_rate 0.05
"""
import argparse

p = argparse.ArgumentParser()
p.add_argument("--users", type=int, default=1000)
p.add_argument("--rescuer_share", type=float, default=0.3, help="share of active users who list pets")
p.add_argument("--unlock_rate", type=float, default=0.10, help="rescuers who pay to unlock tips each month")
p.add_argument("--unlock_avg", type=float, default=5.0, help="RM, pay-what-you-want average")
p.add_argument("--sponsor_rate", type=float, default=0.03, help="non-rescuer visitors who sponsor each month")
p.add_argument("--sponsor_avg", type=float, default=40.0, help="RM per sponsorship")
p.add_argument("--fee_pct", type=float, default=0.03, help="payment processor percentage fee (placeholder)")
p.add_argument("--fee_fixed", type=float, default=1.0, help="RM fixed fee per payment (placeholder)")
p.add_argument("--hosting", type=float, default=0.0, help="RM per month, static hosting free tier")
a = p.parse_args()

rescuers = a.users * a.rescuer_share
visitors = a.users - rescuers
unlocks = rescuers * a.unlock_rate
sponsors = visitors * a.sponsor_rate
gross_unlock = unlocks * a.unlock_avg
gross_sponsor = sponsors * a.sponsor_avg
fees = (gross_unlock + gross_sponsor) * a.fee_pct + (unlocks + sponsors) * a.fee_fixed
running = a.hosting  # inference runs in the browser: RM0
print(f"payments: {unlocks:.0f} unlocks, {sponsors:.0f} sponsorships")
print(f"gross: RM{gross_unlock:.0f} to PetFinder.my, RM{gross_sponsor:.0f} to rescuers")
print(f"processor fees: RM{fees:.0f}; running cost: RM{running:.0f}")
print(f"net to the cause: RM{gross_unlock + gross_sponsor - fees - running:.0f} per {a.users} users per month")
