import asyncio
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sqlalchemy import text
from config.database import async_session_factory

async def main():
    async with async_session_factory() as session:
        result = await session.execute(
            text("""
                SELECT alert_id, pipeline, tier, camera_id, zone_label,
                       raw_confidence, effective_conf, timestamp, suppression_score
                FROM alert_log
                ORDER BY timestamp DESC
                LIMIT 20
            """)
        )
        rows = result.fetchall()
        
        if not rows:
            print("No alerts found in alert_log table.")
            return

        print(f"\n==========================================================================================")
        print(f"                                RECENTLY GENERATED ALERTS ({len(rows)})                           ")
        print(f"==========================================================================================")
        for i, r in enumerate(rows, 1):
            mapping = dict(r._mapping)
            print(f"\n[{i}] Alert ID: {mapping['alert_id']}")
            print(f"    Pipeline      : {mapping['pipeline']}")
            print(f"    Tier          : {mapping['tier']}")
            print(f"    Camera        : {mapping['camera_id']}")
            print(f"    Zone Label    : {mapping['zone_label']}")
            print(f"    Confidence    : raw={mapping['raw_confidence']:.2f} | effective={mapping['effective_conf']:.2f}")
            print(f"    Timestamp     : {mapping['timestamp']}")
            print(f"    Suppr. Score  : {mapping['suppression_score']:.2f}")
        print(f"\n==========================================================================================\n")

if __name__ == "__main__":
    asyncio.run(main())
