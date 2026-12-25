-- Completed open-play passes that end at least 10 units closer to goal, per team, per match played.
SELECT team,
       COUNT(*)                                   AS progressive_passes,
       COUNT(DISTINCT match_id)                   AS matches,
       ROUND(1.0 * COUNT(*) / COUNT(DISTINCT match_id), 1) AS per_match
FROM moves
WHERE kind = 'pass' AND completed = 1 AND (x1 - x0) >= 10
GROUP BY team
ORDER BY per_match DESC
LIMIT 10;
