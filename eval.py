# from tokenizers import Tokenizer
# import gzip, json, glob
#
# tok = Tokenizer.from_file("tokenizer/poc/gurmukhi_bpe_50m.json")
# ratios = []
# for fp in glob.glob("data/processed/sangraha/verified/pan/**/*.jsonl.gz", recursive=True):
#     with gzip.open(fp, "rt", encoding="utf-8") as f:
#         for i, line in enumerate(f):
#             if i >= 2000: break
#             text = json.loads(line)["text"]
#             n = len(tok.encode(text).ids)
#             ratios.append(n / len(text))
#
# ratios.sort()
# print("median tok/char:", ratios[len(ratios)//2])
# print("p90 tok/char:", ratios[int(len(ratios)*0.9)])


# import glob
# import gzip
# import json
# from tokenizers import Tokenizer
#
# # Load your custom trained tokenizer
# tok = Tokenizer.from_file("tokenizer/poc/gurmukhi_bpe_300m_v32k.json")
#
# # Sample text to test subword splits
# sample_text = "ਪੰਜਾਬੀ ਭਾਸ਼ਾ ਸਾਡੀ ਮਾਂ ਬੋਲੀ ਹੈ ਅਤੇ ਅਸੀਂ ਇਸਨੂੰ ਹੋਰ ਅੱਗੇ ਵਧਾਉਣਾ ਚਾਹੁੰਦੇ ਹਾਂ।"
#
# # Encode using Hugging Face tokenizers
# encoding = tok.encode(sample_text)
#
# tokens = encoding.tokens
# ids = encoding.ids
# words = sample_text.split()
#
# print("--- Sentence Level Diagnostic ---")
# print(f"Original Text: {sample_text}")
# print(f"Word Count:    {len(words)}")
# print(f"Token Count:   {len(tokens)}")
# print(f"Fertility:     {len(tokens) / len(words):.2f} tokens/word")
# print(f"Chars/Token:   {len(sample_text) / len(tokens):.2f} chars/token")
# print("\nTokens Breakdown:")
# print(tokens)


from tokenizers import Tokenizer
import unicodedata

tok = Tokenizer.from_file("tokenizer/poc/gurmukhi_bpe_300m_v32k.json")  # your NFKC one
sample = "..."  # pull a few real docs from your corpus
decoded = tok.decode(tok.encode(sample).ids)
print("exact match to original:", decoded.strip() == sample.strip())
print("matches NFKC(original):", decoded.strip() == unicodedata.normalize("NFKC", sample).strip())