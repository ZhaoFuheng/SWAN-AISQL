# Where these queries come from

The `Q*.sql` files in this folder are the BlendSQL authors' queries for SemBench ECOMM.
Repository: https://github.com/CapitalOne-Research/play-by-the-type-rules, path `sembench/src/queries/ecomm/blendsql/`,
commit 6e1b360 (6e1b3606e37ac378131e908b40ac290c1440a7d7).
The files are byte-identical copies under their original file names, except `Q12.sql` and `Q14.sql`: there the
column arguments of one `LLMMap` call carry the name of the CTE they come from (`joined_style_details.id`,
`candidates.local_image_path`, ...). BlendSQL 0.1.30 does not parse the two files as written; the prompts sent to
the model are the same.
They are licensed under the Apache License, Version 2.0, by their authors.
