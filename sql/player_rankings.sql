-- xT added per 90, outfield players with at least 270 minutes, ranked within position group.
SELECT family, player, team, ROUND(minutes) AS minutes, ROUND(xt_added, 3) AS xt_added_p90,
       RANK() OVER (PARTITION BY family ORDER BY xt_added DESC) AS rank_in_group
FROM player_metrics
WHERE minutes >= 270 AND family <> 'GK'
ORDER BY family, rank_in_group;
