# QIXI-2B transition dataset format

Stage 1 can consume a user-provided JSON Lines file via the --dataset option.

Each record must contain:
- text: UTF-8 description of the current observation/state.
- next_text: UTF-8 description of the next state.
- frame: six floats [x,y,z,dx,dy,dz] normalized to [-1,1], or one six-float row per byte patch.
- next_frame: same format for the next state.
- action: MOVE_N, MOVE_S, MOVE_E, MOVE_W, INSPECT, TEST, HELP_PARTNER, REST, or an integer ID from 0 to 7.

Example: qixi2b_transitions.sample.jsonl is a tiny synthetic format example only; it is not a research-quality training corpus.

Command:
~~~bash
python train_stage1.py --backend tpu --train --dataset datasets/qixi2b_transitions.jsonl --steps 1000 --batch-size 1 --sequence-length 8
~~~

The loader indexes byte offsets and reads records lazily; it does not load the entire corpus into RAM. DistributedSampler shards records across initialized workers. Curate and validate the dataset before training; synthetic examples must not be reported as learned factual knowledge.
