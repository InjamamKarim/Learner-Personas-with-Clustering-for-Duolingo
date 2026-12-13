-- Auto-compiled Duolingo Learner Persona Scoring Model (ANSI SQL / Snowflake / BigQuery)
-- Generated directly from fitted ClusteringPreprocessor + KMeans (k=5)
-- Deployment Tier 1: $0 ML serving infrastructure, 100% parity with Python batch model.

WITH audited AS (
    SELECT
        learner_id,
        sessions_per_week,
        avg_session_minutes,
        days_active_last_30,
        longest_streak_days,
        lessons_completed_90d,
        share_sessions_morning,
        share_sessions_weekend,
        share_lessons_new_content,
        days_since_last_active,
        leaderboard_weeks_joined,
        CASE
            WHEN days_active_last_30 < 0 OR days_active_last_30 > 30.0
              OR share_sessions_weekend < 0 OR share_sessions_weekend > 1
              OR share_sessions_morning < 0 OR share_sessions_morning > 1
              OR share_lessons_new_content < 0 OR share_lessons_new_content > 1
              OR leaderboard_weeks_joined < 0 OR leaderboard_weeks_joined > 13.0
              OR sessions_per_week < 0 OR lessons_completed_90d < 0
              OR sessions_per_week > 84.0
              OR COALESCE(avg_session_minutes, 0) > 240.0
              OR (sessions_per_week * COALESCE(avg_session_minutes, 0) / 60.0) > 56.0
              OR lessons_completed_90d > 3600.0
              OR days_since_last_active > 365.0
            THEN 1 ELSE 0
        END AS is_extreme_anomaly,
        CASE
            WHEN sessions_per_week > 84.0
             AND COALESCE(avg_session_minutes, 99.0) < 3.0
            THEN 1 ELSE 0
        END AS is_micro_bot
    FROM analytics.learner_telemetry_90d
),
standardized AS (
    SELECT
        learner_id,
        is_extreme_anomaly,
        is_micro_bot,
        ((LN(1.0 + LEAST(GREATEST(CAST(sessions_per_week AS DOUBLE), 0.200000), 47.010000))) - (1.64212219)) / (0.88912272) AS z_sessions_per_week,
        ((LN(1.0 + LEAST(GREATEST(GREATEST(COALESCE(CAST(avg_session_minutes AS DOUBLE), 11.1000), 1.0), 1.000000), 154.605000))) - (2.62054891)) / (1.03883173) AS z_avg_session_minutes,
        ((LN(1.0 + LEAST(GREATEST(CAST(lessons_completed_90d AS DOUBLE), 3.000000), 2199.300000))) - (4.79180530)) / (1.48032348) AS z_lessons_completed_90d,
        ((LN(1.0 + LEAST(GREATEST(CAST(lessons_completed_90d AS DOUBLE) / GREATEST(CAST(days_active_last_30 AS DOUBLE), 1.0), 0.416422), 519.000000))) - (2.77956243)) / (1.31016852) AS z_lessons_per_active_day,
        ((CAST(days_active_last_30 AS DOUBLE) / 30.0) - (0.46416780)) / (0.35655089) AS z_active_day_rate,
        ((LN(1.0 + LEAST(GREATEST(CAST(longest_streak_days AS DOUBLE), 1.000000), 991.000000))) - (3.18249670)) / (1.82719800) AS z_longest_streak_days,
        ((CAST(share_sessions_morning AS DOUBLE)) - (0.43266452)) / (0.24851931) AS z_share_sessions_morning,
        ((CAST(share_sessions_weekend AS DOUBLE)) - (0.41113467)) / (0.26105688) AS z_share_sessions_weekend,
        ((CAST(share_lessons_new_content AS DOUBLE)) - (0.62819878)) / (0.21778484) AS z_share_lessons_new_content,
        ((LN(1.0 + LEAST(GREATEST(CAST(days_since_last_active AS DOUBLE), 0.000000), 99.000000))) - (1.61806982)) / (1.30085406) AS z_days_since_last_active,
        ((CAST(leaderboard_weeks_joined AS DOUBLE) / 13.0) - (0.26035904)) / (0.29579801) AS z_leaderboard_rate
    FROM audited
),
distances AS (
    SELECT
        learner_id,
        is_extreme_anomaly,
        is_micro_bot,
        SQRT(POWER(z_sessions_per_week - (-0.35176455), 2) + POWER(z_avg_session_minutes - (1.12909040), 2) + POWER(z_lessons_completed_90d - (-0.12251848), 2) + POWER(z_lessons_per_active_day - (0.12827501), 2) + POWER(z_active_day_rate - (-0.51794863), 2) + POWER(z_longest_streak_days - (-0.71544560), 2) + POWER(z_share_sessions_morning - (-0.71454232), 2) + POWER(z_share_sessions_weekend - (1.49020539), 2) + POWER(z_share_lessons_new_content - (0.19747813), 2) + POWER(z_days_since_last_active - (-0.21918006), 2) + POWER(z_leaderboard_rate - (-0.28489741), 2)) AS d_0,
        SQRT(POWER(z_sessions_per_week - (1.14602309), 2) + POWER(z_avg_session_minutes - (0.32284993), 2) + POWER(z_lessons_completed_90d - (1.16820707), 2) + POWER(z_lessons_per_active_day - (0.50245378), 2) + POWER(z_active_day_rate - (0.94566642), 2) + POWER(z_longest_streak_days - (0.80860789), 2) + POWER(z_share_sessions_morning - (-0.23829271), 2) + POWER(z_share_sessions_weekend - (-0.30992868), 2) + POWER(z_share_lessons_new_content - (-0.74554053), 2) + POWER(z_days_since_last_active - (-0.71480197), 2) + POWER(z_leaderboard_rate - (1.71014311), 2)) AS d_1,
        SQRT(POWER(z_sessions_per_week - (-0.86857138), 2) + POWER(z_avg_session_minutes - (-0.72660776), 2) + POWER(z_lessons_completed_90d - (-1.24538469), 2) + POWER(z_lessons_per_active_day - (-0.74007989), 2) + POWER(z_active_day_rate - (-0.72970480), 2) + POWER(z_longest_streak_days - (-0.95793851), 2) + POWER(z_share_sessions_morning - (-0.10565107), 2) + POWER(z_share_sessions_weekend - (-0.06168636), 2) + POWER(z_share_lessons_new_content - (0.07443994), 2) + POWER(z_days_since_last_active - (0.55032769), 2) + POWER(z_leaderboard_rate - (-0.42800357), 2)) AS d_2,
        SQRT(POWER(z_sessions_per_week - (0.67388583), 2) + POWER(z_avg_session_minutes - (-0.53413408), 2) + POWER(z_lessons_completed_90d - (0.45213398), 2) + POWER(z_lessons_per_active_day - (-0.27947647), 2) + POWER(z_active_day_rate - (1.00253395), 2) + POWER(z_longest_streak_days - (1.13649348), 2) + POWER(z_share_sessions_morning - (0.77683127), 2) + POWER(z_share_sessions_weekend - (-0.43614702), 2) + POWER(z_share_lessons_new_content - (-0.32565763), 2) + POWER(z_days_since_last_active - (-0.75720273), 2) + POWER(z_leaderboard_rate - (-0.22548404), 2)) AS d_3,
        SQRT(POWER(z_sessions_per_week - (-0.40246550), 2) + POWER(z_avg_session_minutes - (0.84775957), 2) + POWER(z_lessons_completed_90d - (0.44797479), 2) + POWER(z_lessons_per_active_day - (1.27289120), 2) + POWER(z_active_day_rate - (-0.91033204), 2) + POWER(z_longest_streak_days - (-0.40203920), 2) + POWER(z_share_sessions_morning - (-0.28820026), 2) + POWER(z_share_sessions_weekend - (-0.33389051), 2) + POWER(z_share_lessons_new_content - (0.98713024), 2) + POWER(z_days_since_last_active - (1.33209470), 2) + POWER(z_leaderboard_rate - (-0.13306114), 2)) AS d_4
    FROM standardized
)
SELECT
    learner_id,
    CASE
        WHEN is_extreme_anomaly = 1 THEN -1
        WHEN d_0 <= d_1 AND d_0 <= d_2 AND d_0 <= d_3 AND d_0 <= d_4 THEN 0
        WHEN d_1 <= d_0 AND d_1 <= d_2 AND d_1 <= d_3 AND d_1 <= d_4 THEN 1
        WHEN d_2 <= d_0 AND d_2 <= d_1 AND d_2 <= d_3 AND d_2 <= d_4 THEN 2
        WHEN d_3 <= d_0 AND d_3 <= d_1 AND d_3 <= d_2 AND d_3 <= d_4 THEN 3
        WHEN d_4 <= d_0 AND d_4 <= d_1 AND d_4 <= d_2 AND d_4 <= d_3 THEN 4
        ELSE 0
    END AS cluster_id,
    CASE
        WHEN is_extreme_anomaly = 1 AND is_micro_bot = 1 THEN '-1A: Suspected Automated XP Bot'
        WHEN is_extreme_anomaly = 1 THEN '-1B: Telemetry / Power-User / Shared Anomaly'
        WHEN d_0 <= d_1 AND d_0 <= d_2 AND d_0 <= d_3 AND d_0 <= d_4 THEN 'Weekend Binger'
        WHEN d_1 <= d_0 AND d_1 <= d_2 AND d_1 <= d_3 AND d_1 <= d_4 THEN 'Social Competitor'
        WHEN d_2 <= d_0 AND d_2 <= d_1 AND d_2 <= d_3 AND d_2 <= d_4 THEN 'Dormant Dabbler'
        WHEN d_3 <= d_0 AND d_3 <= d_1 AND d_3 <= d_2 AND d_3 <= d_4 THEN 'Morning Streaker'
        WHEN d_4 <= d_0 AND d_4 <= d_1 AND d_4 <= d_2 AND d_4 <= d_3 THEN 'Burst Crammer'
        ELSE 'Weekend Binger'
    END AS persona_name,
    LEAST(d_0, d_1, d_2, d_3, d_4) AS nearest_centroid_distance
FROM distances;
