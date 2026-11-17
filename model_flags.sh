MODEL_FLAGS="--use-transducer 0 --use-ctc 1 --use-attention-decoder 0 \
  --output-downsampling-factor 1 \
  --num-encoder-layers 2,2,2,2,2,2 \
  --feedforward-dim 384,384,384,384,384,384 \
  --encoder-dim 128,192,192,192,192,128 \
  --encoder-unmasked-dim 128,128,128,128,128,128"
TRAIN_FLAGS="--world-size 1 --start-epoch 1 --use-fp16 1 \
  --use-cr-ctc 1 --enable-spec-aug 0 --cr-loss-scale 0.2 --time-mask-ratio 2.5 \
  --enable-musan 0 --max-duration 600"
