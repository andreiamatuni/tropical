import math
import os
import uuid

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class TinyStoriesLoader:
    def __init__(
        self,
        context_length=32,
        vocab_size=5000,
        load_from_tokenizer_path=None,
        data_subset=None,
    ):
        self.context_length = context_length
        self.vocab_target = vocab_size
        self.data_tokens = []
        self.tokenizer = None
        self.data_subset = data_subset

        if load_from_tokenizer_path:
            print(f"loading tokenizer from {load_from_tokenizer_path}...")
            self.tokenizer = Tokenizer.from_file(load_from_tokenizer_path)
        else:
            text = self.load_huggingface_data()
            if text:
                print("TinyStories loaded.")
                self.train_tokenizer(text)
                self.prepare_data(text)
            else:
                print("Failed to load data.")

    def load_huggingface_data(self):
        print(f"loading TinyStories dataset")
        try:
            dataset = load_dataset("roneneldan/TinyStories", split="train")

            if self.data_subset:
                subset_data = dataset[: self.data_subset]
                full_text = " ".join(subset_data["text"])
            else:
                print("Warning: Loading full TinyStories dataset into memory...")
                full_text = " ".join(dataset["text"])

            return full_text
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return None

    def train_tokenizer(self, text):
        print("training Byte-Level BPE Tokenizer...")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()

        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_target,
            special_tokens=["[PAD]", "[UNK]", "[EOS]"],
            show_progress=True,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        tokenizer.train_from_iterator(text.split("\n"), trainer=trainer)
        self.tokenizer = tokenizer
        print(f"BPE Vocabulary Size: {tokenizer.get_vocab_size()}")

    def prepare_data(self, text):
        print("encoding data...")
        self.data_tokens = self.tokenizer.encode(text).ids
        print(f"total tokens: {len(self.data_tokens)}")

    def get_batches(self, batch_size=32):
        X, Y = [], []
        stride = self.context_length // 2
        for i in range(0, len(self.data_tokens) - self.context_length, stride):
            ctx = self.data_tokens[i : i + self.context_length]
            tgt = self.data_tokens[i + 1 : i + self.context_length + 1]
            if len(ctx) == self.context_length and len(tgt) == self.context_length:
                X.append(ctx)
                Y.append(tgt)
            if len(X) == batch_size:
                yield torch.tensor(X), torch.tensor(Y)
                X, Y = [], []

    def get_num_batches(self, batch_size):
        stride = self.context_length // 2
        stop = len(self.data_tokens) - self.context_length
        if stop <= 0:
            return 0

        num_windows = (stop + stride - 1) // stride

        return num_windows // batch_size

    @property
    def vocab_size(self):
        return self.tokenizer.get_vocab_size()
