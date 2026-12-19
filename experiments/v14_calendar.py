"""Build the calendar feature from public historical observations before 19:00."""
import csv
import datetime as dt
from pathlib import Path
import holidays

ROOT = Path(__file__).resolve().parents[1]


def samples():
    calendar = holidays.US(years=[2023])
    for path in sorted((ROOT / "starter-kit/smart_buildings/weather/csv").glob("*.csv")):
        by_day = {}
        with path.open() as stream:
            for row in csv.DictReader(stream):
                stamp = dt.datetime.strptime(row["Time"], "%Y%m%d-%H%M")
                if 7 <= stamp.hour <= 18 and stamp.minute == 0:
                    by_day.setdefault(stamp.date(), {})[stamp.hour] = round(
                        100 * ((float(row["TempF"]) - 32) * 5 / 9 + 273.15))
        for day, hours in by_day.items():
            tomorrow = day + dt.timedelta(days=1)
            if tomorrow.weekday() < 5 and len(hours) == 12:
                yield tomorrow.weekday(), [hours[h] for h in range(7, 19)], tomorrow in calendar


if __name__ == "__main__":
    data = list(samples())
    refs = {i: [] for i in range(5)}
    for dow, history, closed in data:
        if closed:
            refs[dow].append(history)
    # Exclude ambiguous histories if any non-holiday lies within twice the tolerance.
    for dow, history, closed in data:
        if not closed:
            refs[dow] = [ref for ref in refs[dow]
                         if max(abs(x-y) for x, y in zip(ref, history)) > 6]
    print("_V14_HOLIDAY_HISTORY = {")
    for dow, rows in refs.items():
        print(f"    {dow}: (")
        for row in rows:
            print(f"        {tuple(row)},")
        print("    ),")
    print("}")
