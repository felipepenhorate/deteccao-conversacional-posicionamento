#!/usr/bin/env python3
import argparse
import copy
import json
import random
import re
import sys
import tarfile
import zipfile
from datetime import datetime
from os import listdir
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

random.seed(0)
np.random.seed(0)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Datasets" / "SemEval 2017"

POSSIBLE_NAMES = ['John', 'Paul', 'Lily', 'Noah', 'Olivia', 'James', 'Lucas', 'Emma', 'Amelia', 'Henry', 'Liam', 'Charlotte', 'Elijah', 'Ava', 'William', 'Sophia', 'Benjamin', 'Isabella', 'Mia', 'Evelyn', 'Theodore', 'Harper']

STANCE_LABELS = {'deny', 'support', 'query', 'comment'}

OLD_PROMPT_TEMPLATE = """You are an evaluator who needs to evaluate a conversation about a news in Twitter. This news needs to be checked whether it is a fake news or not. Your job is to decide if the current tweet support, deny, query or add a comment about the subject of the news. You need to only complete with one of the following stance: support, deny, query or comment. 

When an user support that the news is true, they NEED to be classified as support. This can be show by it's own messages or when the user is in favor of an user that supports the news.
When an user questions the validity of the news, consider it a lie or asks for other users to refute it, they NEED to be classified as deny. This can be show by it's own messages or when the user is in favor of an user that denies the news.
When an user is asking about new information regarding the news, they NEED to be classified as query.
When the user does not adds more information about the news or is not in favor or against other user, they NEED to be classified as comment.

Conversation:"""

NEW_PROMPT = """You are evaluating a Twitter conversation about a news story that may be fake. Your task is to classify the stance of a specific tweet within this conversation regarding the original tweet that started the discussion. The original tweet always supports the news, regardless of its veracity.

Stance classifications:

- support: The tweet agrees with the original tweet, confirms the news is true, or aligns with users who support the news or the original tweet.

- deny: The tweet disagrees with the original tweet, questions the news's validity, calls it a lie, asks for refutation, or aligns with users who deny the news.

- query: The tweet seeks new information or additional details about the news.

- comment: The tweet does not add new information about the news and does not take a stance for or against it.

Input format:

- Original Tweet: {original_tweet}

- Conversation: {conversation}

- Current Tweet: {current_tweet}

Task:

Given the original tweet, the conversation (a series of tweets responding to the original), and the current tweet (one of the tweets in the conversation), classify the stance of the current tweet regarding the original tweet. Consider the context provided by the conversation to determine whether the current tweet supports, denies, queries, or comments on the news story."""

NEW_PROMPT_TRAIN = """You are evaluating a Twitter conversation about a news story that may be fake. Your task is to classify the stance of a specific tweet within this conversation regarding the original tweet that started the discussion. The original tweet always supports the news, regardless of its veracity.

Stance classifications:

- Support: The tweet agrees with the original tweet, confirms the news is true, or aligns with users who support the news or the original tweet.

- Deny: The tweet disagrees with the original tweet, questions the news's validity, calls it a lie, asks for refutation, or aligns with users who deny the news.

- Query: The tweet seeks new information or additional details about the news.

- Comment: The tweet does not add new information about the news and does not take a stance for or against it.

Input format:

- Original Tweet: {original_tweet}

- Conversation: {conversation}

- Current Tweet: {current_tweet}

Task:

Given the original tweet, the conversation (a series of tweets responding to the original), and the current tweet (one of the tweets in the conversation), classify the stance of the current tweet regarding the original tweet. Consider the context provided by the conversation to determine whether the current tweet supports, denies, queries, or comments on the news story. Provide only one word as your answer: support, deny, query, or comment."""

NEW_PROMPT_ENDING = """ Return the output ONLY as a json in the format {"stance": "predicted_stance"}. Do not output anything else but the json"""

COT_PROMPT_TEMPLATE = """**Prompt: Identifying Stance of Messages in Conversations**

**Role:** Imagine you are a researcher that wants to identify the stance of users in conversations about news, particularly focusing on determining if the news is fake or not.

**Task:** Identify the stance of a given user message within a conversation about a particular news item, especially when the news's veracity is in question.

**Possible Stances:**

- Support: The current message asserts the original message is true, aligns with someone who does or simply repeats exactly what the original message said.

- Deny: The current message questions the original message's validity, considers it a lie, or asks others to refute it.

- Query: The current message seeks new information about the original message or questions about it..

- Comment: The current message neither adds new information about the original message nor takes a stance on it.

**Your Job:** Given the original message, the entire conversation, and a specific current message within that conversation, provide the stance you think this message should be assigned with a reasoning explanation about why the current message was assigned the predicted stance. This explanation should consider the content of the current message as well as its context within the overall conversation.

**Additional Instructions**

- In the messages whenever you see a word like [User_N] it is a mention to another user in the conversation (or outside of it with the [OTHER_USER] tag)

**Structure:**

- **Original Message:** {original_tweet}

- **Conversation:**
<conversation>
{conversation}
</conversation>

- **Current Message:** {current_tweet}

- **Current User (who wrote the Current Message):** {current_user}

"""

COT_PROMPT_ENDING = """**Output:** A json with two keys: explanation and stance in the format {"explanation": "placeholder", "stance": "placeholder"}. The explanation value is a step-by-step reasoning explaining why the current message should be assigned the predicted stance label, based on its content and the context provided by the original message and the conversation. The stance value is the predicted stance, that should be ONLY one word: support, deny, query or comment.

Let's Begin!"""


def ensure_dataset(data_dir):
    if data_dir is not None:
        root = Path(data_dir)
        if not (root / 'semeval2017-task8-dataset').is_dir() or not (root / 'semeval2017-task8-test-data').is_dir() or not (root / 'subtaska.json').is_file():
            sys.exit(f"Data not found at {root}. Expected 'semeval2017-task8-dataset/', 'semeval2017-task8-test-data/' and 'subtaska.json'.")
        return root

    extracted = SCRIPT_DIR / 'semeval2017-task8-dataset'
    if (extracted / 'rumoureval-data').is_dir() and (extracted / 'traindev/rumoureval-subtaskA-train.json').is_file() \
            and (SCRIPT_DIR / 'semeval2017-task8-test-data').is_dir() and (SCRIPT_DIR / 'subtaska.json').is_file():
        return SCRIPT_DIR

    zip_path = SCRIPT_DIR / 'semeval2017-task8-dataset.zip'
    tar_path = SCRIPT_DIR / 'rumoureval2017-test.tar.bz2'
    if not zip_path.is_file() or not tar_path.is_file():
        sys.exit("Dataset not found. Download semeval2017-task8-dataset.zip and rumoureval2017-test.tar.bz2 from "
                 "https://alt.qcri.org/semeval2017/task8/index.php?id=data-and-tools and place them in this folder.")
    print("Extracting semeval2017-task8-dataset.zip ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(SCRIPT_DIR)
    print("Extracting rumoureval2017-test.tar.bz2 ...")
    with tarfile.open(tar_path, 'r:bz2') as tar:
        tar.extractall(SCRIPT_DIR)
    if not (SCRIPT_DIR / 'subtaska.json').is_file():
        sys.exit("Test labels not found. Download subtaska.json (gold standard test data) from "
                 "https://alt.qcri.org/semeval2017/task8/data/uploads/subtaska.json and place it in this folder.")
    return SCRIPT_DIR


def load_labels(data_root):
    with open(data_root / 'semeval2017-task8-dataset/traindev/rumoureval-subtaskA-train.json') as f:
        labels_train = json.load(f)
    with open(data_root / 'semeval2017-task8-dataset/traindev/rumoureval-subtaskA-dev.json') as f:
        labels_dev = json.load(f)
    with open(data_root / 'subtaska.json') as f:
        labels_test = json.load(f)
    labels_train.update(labels_dev)
    labels = {}
    labels.update(labels_train)
    labels.update(labels_test)
    return labels


def fill_graph(G, current_node, current_adj):
    for node in current_adj:
        G.add_edge(current_node, node)
        if current_adj[node] != []:
            fill_graph(G, node, current_adj[node])


def load_thread(current_thread, G, tweet_data):
    with open(current_thread / 'structure.json') as f:
        structure = json.load(f)

    source_path = current_thread / 'source-tweet'
    source_name = listdir(source_path)[0]
    with open(source_path / source_name) as f:
        tweet_data[source_name.replace('.json', '')] = json.load(f)

    replies_path = current_thread / 'replies'
    for reply_name in listdir(replies_path):
        with open(replies_path / reply_name) as f:
            tweet_data[reply_name.replace('.json', '')] = json.load(f)

    for source_node in structure:
        fill_graph(G, source_node, structure[source_node])


def build_graphs(data_root):
    G_train = nx.DiGraph()
    tweet_data_train = {}
    subject_folder = data_root / 'semeval2017-task8-dataset/rumoureval-data'
    for subject in listdir(subject_folder):
        thread_folder = subject_folder / subject
        for thread in listdir(thread_folder):
            load_thread(thread_folder / thread, G_train, tweet_data_train)

    G_test = nx.DiGraph()
    tweet_data_test = {}
    thread_folder = data_root / 'semeval2017-task8-test-data'
    for thread in listdir(thread_folder):
        load_thread(thread_folder / thread, G_test, tweet_data_test)

    return G_train, tweet_data_train, G_test, tweet_data_test


def set_data(G, tweet_data, labels):
    nx.set_node_attributes(G, tweet_data, 'data')
    nx.set_node_attributes(G, 'missing', 'label')
    nx.set_node_attributes(G, labels, 'label')


def set_embbed(G, model, emb_cache):
    with torch.no_grad():
        for node in tqdm(list(G.nodes())):
            if 'data' in G.nodes[node]:
                text = G.nodes[node]['data']['text']
            else:
                text = ''
            if node not in emb_cache:
                emb_cache[node] = model.encode([text])[0]
            G.nodes[node]['emb'] = emb_cache[node]


def build_train_data(G_train):
    train_data = {}
    for label in STANCE_LABELS:
        nodes = [G_train.nodes[node] for node in list(G_train.nodes())
                 if 'data' in G_train.nodes[node] and G_train.nodes[node]['label'] == label]
        train_data[label] = sorted(nodes, key=lambda x: datetime.strptime(x['data']['created_at'], "%a %b %d %H:%M:%S %z %Y"))
    return train_data


def get_elegible_values(sublist, current_date_string):
    return [node for node in sublist if datetime.strptime(node['data']['created_at'], "%a %b %d %H:%M:%S %z %Y") < datetime.strptime(current_date_string, "%a %b %d %H:%M:%S %z %Y")]


def get_previous_data_path(G, node, current_list):
    predecessors = [pred for pred in G.predecessors(node)]
    if len(predecessors) > 0:
        chosen_pred = random.choice(predecessors)
        current_list.append(chosen_pred)
        current_list = get_previous_data_path(G, chosen_pred, current_list)
    return current_list


def get_previous_data_all(G, node, current_list):
    predecessors = [pred for pred in G.predecessors(node)]
    if len(predecessors) > 0:
        current_list.extend(predecessors)
        current_list = list(set(current_list))
        for predecessor in predecessors:
            pred_list = get_previous_data_all(G, predecessor, current_list)
            current_list.extend(pred_list)
            current_list = list(set(current_list))
    return current_list


def get_most_similar_index(emb_current, emb_candidates):
    similarity = cosine_similarity(emb_current, emb_candidates)
    sorted_index = np.argsort(similarity[0])
    return sorted_index[-1]


def filter_mentions(text, user_to_id=None, ids_to_name=None, bracketed=False):
    user_to_id = user_to_id if user_to_id is not None else {}
    ids_to_name = ids_to_name if ids_to_name is not None else {}
    mentions = re.findall(r'[＠@]([^][\s#<>|{}]+)', text)
    for mention in mentions:
        if mention in user_to_id:
            to_be_replaced = ids_to_name[user_to_id[mention]]
            if bracketed:
                to_be_replaced = '[' + to_be_replaced + ']'
        else:
            to_be_replaced = '[OTHER_USER]'
        text = text.replace('@' + mention, to_be_replaced)
    return text


def get_expansion(G, train_data, to_classify_node, labels_in_prompt, expand):
    if not expand:
        return []
    expanded_prompt = []
    if len(labels_in_prompt) == 0:
        for missing_label in STANCE_LABELS - labels_in_prompt:
            if 'data' not in G.nodes[to_classify_node]:
                continue
            candidates = get_elegible_values(train_data[missing_label], G.nodes[to_classify_node]['data']['created_at'])
            if len(candidates) == 0:
                continue
            emb_candidates = np.array([x['emb'] for x in candidates])
            emb_current = np.array([G.nodes[to_classify_node]['emb']])
            most_similar_index = get_most_similar_index(emb_current, emb_candidates)
            expanded_prompt.append(candidates[most_similar_index])
    return expanded_prompt


def assign_names(ids_in_conversation, name_mode):
    current_names = copy.deepcopy(POSSIBLE_NAMES)
    ids_to_name = {}
    for ids in ids_in_conversation:
        if name_mode == 'fixed':
            new_name = current_names.pop(0)
        else:
            new_name = current_names.pop(random.randint(0, len(current_names) - 1))
        ids_to_name[ids] = new_name
    return ids_to_name


def generate_prompts(G, train_data, style, conversation_mode, expand, split, ending=None):
    nodes_prompts = {}
    for to_classify_node in tqdm(list(G.nodes())):
        if G.nodes[to_classify_node]['label'] == 'missing':
            continue
        current_prompt_list = []
        if conversation_mode == 'all':
            current_prompt_list = get_previous_data_all(G, to_classify_node, current_prompt_list)
        else:
            current_prompt_list = get_previous_data_path(G, to_classify_node, current_prompt_list)
        current_prompt_list.reverse()

        first_node = None
        if len(current_prompt_list) == 0:
            first_node = to_classify_node
        else:
            first_node = current_prompt_list[0]

        user_to_id = {}
        for user_id in current_prompt_list:
            if 'data' in G.nodes[user_id]:
                name = G.nodes[user_id]['data']['user']['screen_name']
                user_to_id[name] = user_id

        labels_in_prompt = set()
        for node in current_prompt_list:
            labels_in_prompt.add(G.nodes[node]['label'])

        prompts = [OLD_PROMPT_TEMPLATE] if style == 'old' else []
        expanded_prompt = get_expansion(G, train_data, to_classify_node, labels_in_prompt, expand)

        if style == 'cot':
            ids_in_conversation = copy.deepcopy(current_prompt_list)
            ids_in_conversation.append(to_classify_node)
            ids_to_name = {}
            index_to_user = 1
            for ids in ids_in_conversation:
                if ids not in ids_to_name:
                    ids_to_name[ids] = f"User_{index_to_user}"
                    index_to_user += 1
        else:
            ids_in_conversation = [to_classify_node]
            ids_in_conversation.extend(current_prompt_list)
            for current_node in expanded_prompt:
                ids_in_conversation.append(str(current_node['data']['id']))
            if split == 'train' and len(ids_in_conversation) > len(POSSIBLE_NAMES):
                continue
            ids_to_name = assign_names(ids_in_conversation, 'random')

        for current_node in expanded_prompt:
            node_id = str(current_node['data']['id'])
            string_prompt = ids_to_name[node_id] + ' said "'
            string_prompt += current_node['data']['text'] + '"'
            prompts.append(string_prompt)
            prompts.append(ids_to_name[node_id] + ' wants to ' + current_node['label'] + ' the subject')

        previous_user = None
        for current_node in current_prompt_list:
            if not previous_user:
                string_prompt = ids_to_name[current_node] + ' said "'
            elif style == 'cot':
                string_prompt = ids_to_name[current_node] + ' replied to ' + ids_to_name[previous_user] + ' "'
            else:
                string_prompt = ids_to_name[current_node] + ' answered ' + ids_to_name[previous_user] + ' "'
            if 'data' in G.nodes[current_node]:
                string_prompt += G.nodes[current_node]['data']['text'] + '"'
                prompts.append(string_prompt)
                if style == 'cot':
                    prompts.append(ids_to_name[current_node] + ' wants to ' + G.nodes[current_node]['label'] + ' the original message')
                else:
                    prompts.append(ids_to_name[current_node] + ' wants to ' + G.nodes[current_node]['label'] + ' the subject')
            previous_user = current_node

        label = G.nodes[to_classify_node]['label']
        bracketed = style == 'cot'

        if style == 'old':
            if len(current_prompt_list):
                last_node = current_prompt_list[-1]
                string_prompt = ids_to_name[to_classify_node] + ' answered ' + ids_to_name[last_node] + ' "'
            else:
                string_prompt = ids_to_name[to_classify_node] + ' said "'
            string_prompt += G.nodes[to_classify_node]['data']['text'] + '"'
            prompts.append(string_prompt)
            prompts.append(f'\nGiven the conversation, what is {ids_to_name[to_classify_node]} stance regarding the news? Think step by step and answer with ONLY one word: support, deny, query or comment.\nAnswer:')
            prompt_str = '\n'.join(prompts)
            nodes_prompts[to_classify_node] = {'prompt': filter_mentions(prompt_str, user_to_id=user_to_id, ids_to_name=ids_to_name, bracketed=bracketed), 'label': label}
        else:
            current_tweet = filter_mentions(G.nodes[to_classify_node]['data']['text'], user_to_id=user_to_id, ids_to_name=ids_to_name, bracketed=bracketed)
            original_tweet = G.nodes[first_node]['data']['text'] if 'data' in G.nodes[first_node] else ''
            original_tweet = filter_mentions(original_tweet, user_to_id=user_to_id, ids_to_name=ids_to_name, bracketed=bracketed)
            conversation = filter_mentions('\n'.join(prompts), user_to_id=user_to_id, ids_to_name=ids_to_name, bracketed=bracketed)

            if style == 'cot':
                prompt_str = COT_PROMPT_TEMPLATE.format(original_tweet=original_tweet, conversation=conversation, current_tweet=current_tweet, current_user=ids_to_name[to_classify_node]) + COT_PROMPT_ENDING
            elif split == 'train':
                prompt_str = NEW_PROMPT_TRAIN.format(original_tweet=original_tweet, conversation=conversation, current_tweet=current_tweet)
            else:
                prompt_str = NEW_PROMPT.format(original_tweet=original_tweet, conversation=conversation, current_tweet=current_tweet) + NEW_PROMPT_ENDING
            nodes_prompts[to_classify_node] = {'prompt': prompt_str, 'label': label}
    return nodes_prompts


DATASETS = [
    {'key': 'prompt_eval', 'name': 'Create Prompts - Mistral', 'split': 'test', 'style': 'old', 'conversation': 'path', 'expand': True,
     'outputs': ('prompt_eval.json',)},
    {'key': 'prompt_eval_metalearning', 'name': 'Create Prompts - Improved Prompt QwQ', 'split': 'test', 'style': 'new', 'conversation': 'all', 'expand': False,
     'outputs': ('prompt_eval_metalearning.json',)},
    {'key': 'prompt_eval_cot', 'name': 'Create Prompts - Chain of Thoughts', 'split': 'test', 'style': 'cot', 'conversation': 'all', 'expand': False,
     'outputs': ('prompt_eval_cot.json',)},
    {'key': 'to_train_prompts', 'name': 'Create Train- Prompts', 'split': 'train', 'style': 'old', 'conversation': 'path', 'expand': True,
     'outputs': ('to_train_prompts.json',)},
    {'key': 'to_train_prompts_metalearning', 'name': 'Create Train- Prompts (Meta Learning)', 'split': 'train', 'style': 'new', 'conversation': 'path', 'expand': True,
     'outputs': ('to_train_prompts_metalearning.json',)},
]


def build_scope(data_root, model, emb_cache):
    G_train, tweet_data_train, G_test, tweet_data_test = build_graphs(data_root)
    labels = load_labels(data_root)
    set_data(G_train, tweet_data_train, labels)
    set_data(G_test, tweet_data_test, labels)
    set_embbed(G_train, model, emb_cache)
    set_embbed(G_test, model, emb_cache)
    train_data = build_train_data(G_train)
    return G_train, G_test, train_data


def generate_dataset(ds, scope, output_dir):
    G_train, G_test, train_data = scope
    random.seed(0)
    np.random.seed(0)
    output_file = ds['outputs'][0]
    G = G_train if ds['split'] == 'train' else G_test
    print(f"[{ds['name']}] generating ...")
    nodes_prompts = generate_prompts(G, train_data, ds['style'], ds['conversation'], ds['expand'], ds['split'])
    with open(output_dir / output_file, 'w') as f:
        json.dump(nodes_prompts, f)
    print(f"[{ds['name']}] wrote {output_file} ({len(nodes_prompts)} entries)")


def main():
    parser = argparse.ArgumentParser(description='Generate all SemEval 2017 RumourEval stance datasets from the raw data.')
    parser.add_argument('--only', nargs='+', metavar='KEY', help='only generate the given datasets (keys)')
    parser.add_argument('--list', action='store_true', help='list available dataset keys and exit')
    parser.add_argument('--data-dir', help='path to the extracted dataset folder (auto-extracts if omitted)')
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR), help='where to save the generated datasets')
    args = parser.parse_args()

    if args.list:
        for ds in DATASETS:
            print(f"{ds['key']:30s} {ds['name']}")
        return

    selected = DATASETS
    if args.only:
        keys = set(args.only)
        selected = [ds for ds in DATASETS if ds['key'] in keys]
        missing = keys - {ds['key'] for ds in DATASETS}
        if missing:
            sys.exit(f"Unknown dataset keys: {sorted(missing)}. Use --list to see available keys.")

    data_root = ensure_dataset(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data root: {data_root}")
    print(f"Output dir: {output_dir}")
    print("Loading sentence transformer (all-MiniLM-L6-v2) ...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')

    emb_cache = {}
    print("Building graphs ...")
    scope = build_scope(data_root, model, emb_cache)
    for ds in selected:
        generate_dataset(ds, scope, output_dir)

    print("Done.")


if __name__ == '__main__':
    main()
