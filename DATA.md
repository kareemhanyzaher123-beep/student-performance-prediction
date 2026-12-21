# Data dictionary

**Source:** Open University Learning Analytics Dataset (OULAD), Kuzilek, Hlosta & Zdrahal (2017), licence CC BY 4.0.
The records are anonymised. Only information dated day 60 or earlier is used as input.

## Targets
| Name | Task | Meaning |
|---|---|---|
| `at_risk` | classification | 1 if the final result is Fail or Withdrawn, else 0 |
| `future_avg_score` | regression | mean score (0-100) of non-exam assessments due after day 60 |

## Input features
| Feature | Meaning |
|---|---|
| code_module | course code (AAA ... GGG) |
| gender | M or F |
| region | where the student lived |
| highest_education | highest qualification on entry |
| imd_band | deprivation band of the home area (0-10% is the most deprived) |
| age_band | age group |
| disability | declared disability (Y/N) |
| num_of_prev_attempts | earlier attempts at this course |
| studied_credits | total credits being studied |
| date_registration | registration day relative to course start (negative = before) |
| module_presentation_length | course length in days |
| total_clicks | clicks on the learning platform up to day 60 |
| active_days | number of days with any activity |
| distinct_materials | number of different materials opened |
| last_active_day | last day with activity |
| pre_course_clicks | clicks before the course started |
| clicks_oucontent | clicks on course content pages |
| clicks_forumng | clicks on forums |
| clicks_quiz | clicks on quizzes |
| clicks_resource | clicks on files and resources |
| clicks_homepage | clicks on the course home page |
| clicks_subpage | clicks on sub-pages |
| clicks_other | all other activity types |
| early_due | assessments due by day 60 |
| early_submitted | how many of those were submitted by day 60 |
| early_avg_score | average score of those submitted |
| early_min_score | lowest of those scores |
| early_late | how many were submitted late |

## Engineered features
| Feature | Formula |
|---|---|
| clicks_per_active_day | total_clicks / active_days |
| submission_rate | early_submitted / early_due |
| late_rate | early_late / early_submitted |
| days_since_active | 60 - last_active_day |
| forum_share | clicks_forumng / total_clicks |

## Limitations
One UK distance-learning university (2013-2014); sensitive attributes are inputs and fairness was not audited.
