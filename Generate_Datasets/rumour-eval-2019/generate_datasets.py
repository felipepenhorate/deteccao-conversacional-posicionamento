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
import pytz
import torch
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

random.seed(0)
np.random.seed(0)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Datasets" / "SemEval 2019"

POSSIBLE_NAMES = ['John', 'Paul', 'Lily', 'Noah', 'Olivia', 'James', 'Lucas', 'Emma', 'Amelia', 'Henry', 'Liam', 'Charlotte', 'Elijah', 'Ava', 'William', 'Sophia', 'Benjamin', 'Isabella', 'Mia', 'Evelyn', 'Theodore', 'Harper', 'Michael', 'Elizabeth', 'Robert', 'David']

STANCE_LABELS = {'deny', 'support', 'query', 'comment'}

OLD_PROMPT_TEMPLATE = """You are an evaluator who needs to evaluate a conversation about a news in Twitter. This news needs to be checked whether it is a fake news or not. Your job is to decide if the current tweet support, deny, query or add a comment about the subject of the news. You need to only complete with one of the following stance: support, deny, query or comment. 

When an user support that the news is true, they NEED to be classified as support. This can be show by it's own messages or when the user is in favor of an user that supports the news.
When an user questions the validity of the news, consider it a lie or asks for other users to refute it, they NEED to be classified as deny. This can be show by it's own messages or when the user is in favor of an user that denies the news.
When an user is asking about new information regarding the news, they NEED to be classified as query.
When the user does not adds more information about the news or is not in favor or against other user, they NEED to be classified as comment.

Conversation:"""

NEW_PROMPT_FULL = """You are evaluating a conversation about a news story that may be fake. Your task is to classify the stance of a specific message within this conversation regarding the first message that started the discussion. The first message always supports the news, regardless of its veracity.

Stance classifications:

- support: The message agrees with the first message, confirms the news is true, or aligns with users who support the news or the first message.

- deny: The message disagrees with the first message, questions the news's validity, calls it a lie, asks for refutation, or aligns with users who deny the news.

- query: The message seeks new information or additional details about the news.

- comment: The message does not add new information about the news and does not take a stance for or against it.

Input format:

- First Message: {first_message}

- Conversation: {conversation}

- Current Message: {current_message}

Task:

Given the first message, the conversation (a series of messages responding to the first), and the current message (one of the message in the conversation), classify the stance of the current message regarding the first message. Consider the context provided by the conversation to determine whether the current message supports, denies, queries, or comments on the news story.
Think step by step and answer with ONLY one word: support, deny, query or comment.
Answer:"""

NEW_PROMPT_ONLY_QUESTION = """You are evaluating a conversation about a news story that may be fake. Your task is to classify the stance of a specific message within this conversation regarding the first message that started the discussion.

Stance classifications:

- support: The message agrees with the news story, confirms the news is true, or aligns with users who support the news.

- deny: The message disagrees with the news story, questions the news's validity, calls it a lie, asks for refutation, or aligns with users who deny the news.

- query: The message seeks new information or additional details about the news.

- comment: The message does not add new information about the news and does not take a stance for or against it.

Input format:

- Current Message: {current_message}

Task:

Given the current message (one of the message in the conversation), classify the stance of the current message regarding the news story. Consider the context provided by the conversation to determine whether the current message supports, denies, queries, or comments on the news story.
Think step by step and answer with ONLY one word: support, deny, query or comment.
Answer:"""

NEW_PROMPT_FIRST_CURRENT = """You are evaluating a conversation about a news story that may be fake. Your task is to classify the stance of a specific message within this conversation regarding the first message that started the discussion. The first message always supports the news, regardless of its veracity.

Stance classifications:

- support: The message agrees with the first message, confirms the news is true, or aligns with users who support the news or the first message.

- deny: The message disagrees with the first message, questions the news's validity, calls it a lie, asks for refutation, or aligns with users who deny the news.

- query: The message seeks new information or additional details about the news.

- comment: The message does not add new information about the news and does not take a stance for or against it.

Input format:

- First Message: {first_message}

- Current Message: {current_message}

Task:

Given the first message and the current message (one of the message in the conversation), classify the stance of the current message regarding the first message. Consider the context provided by the conversation to determine whether the current message supports, denies, queries, or comments on the news story.
Think step by step and answer with ONLY one word: support, deny, query or comment.
Answer:"""


def ensure_dataset(data_dir):
    if data_dir is not None:
        root = Path(data_dir)
        if not (root / 'rumoureval-2019-training-data').is_dir() or not (root / 'final-eval-key.json').is_file():
            sys.exit(f"Data not found at {root}. Expected 'rumoureval-2019-training-data/' and 'final-eval-key.json'.")
        return root

    extracted = SCRIPT_DIR / 'rumoureval2019'
    if (extracted / 'rumoureval-2019-training-data').is_dir() and (extracted / 'final-eval-key.json').is_file():
        return extracted

    tar_path = SCRIPT_DIR / 'rumoureval2019.tar.bz2'
    if not tar_path.is_file():
        sys.exit("Dataset not found. Download rumoureval2019.tar.bz2 from "
                 "https://figshare.com/articles/dataset/RumourEval_2019_data/8845580?file=16188500 "
                 "and place it in this folder.")
    print("Extracting rumoureval2019.tar.bz2 ...")
    with tarfile.open(tar_path, 'r:bz2') as tar:
        tar.extractall(SCRIPT_DIR)
    for zip_name in ('rumoureval-2019-training-data.zip', 'rumoureval-2019-test-data.zip'):
        zip_path = extracted / zip_name
        print(f"Extracting {zip_name} ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extracted)
    return extracted


def load_labels(data_root):
    with open(data_root / 'rumoureval-2019-training-data/train-key.json') as f:
        labels_train = json.load(f)['subtaskaenglish']
    with open(data_root / 'rumoureval-2019-training-data/dev-key.json') as f:
        labels_dev = json.load(f)['subtaskaenglish']
    with open(data_root / 'final-eval-key.json') as f:
        labels_test = json.load(f)['subtaskaenglish']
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


def build_graphs(data_root, include_reddit):
    G_train = nx.DiGraph()
    tweet_data_train = {}
    subject_folder = data_root / 'rumoureval-2019-training-data/twitter-english'
    for subject in listdir(subject_folder):
        thread_folder = subject_folder / subject
        for thread in listdir(thread_folder):
            load_thread(thread_folder / thread, G_train, tweet_data_train)

    if include_reddit:
        reddit_folder = data_root / 'rumoureval-2019-training-data/reddit-training-data'
        for thread in listdir(reddit_folder):
            load_thread(reddit_folder / thread, G_train, tweet_data_train)
        reddit_folder = data_root / 'rumoureval-2019-training-data/reddit-dev-data'
        for thread in listdir(reddit_folder):
            load_thread(reddit_folder / thread, G_train, tweet_data_train)

    G_test = nx.DiGraph()
    tweet_data_test = {}
    if include_reddit:
        reddit_folder = data_root / 'rumoureval-2019-test-data/reddit-test-data'
        for thread in listdir(reddit_folder):
            load_thread(reddit_folder / thread, G_test, tweet_data_test)

    twitter_folder = data_root / 'rumoureval-2019-test-data/twitter-en-test-data'
    for subject in listdir(twitter_folder):
        thread_folder = twitter_folder / subject
        for thread in listdir(thread_folder):
            load_thread(thread_folder / thread, G_test, tweet_data_test)

    return G_train, tweet_data_train, G_test, tweet_data_test


def set_data(G, tweet_data, labels):
    nx.set_node_attributes(G, tweet_data, 'data')
    nx.set_node_attributes(G, 'missing', 'label')
    nx.set_node_attributes(G, labels, 'label')


utc = pytz.UTC


def convert_node_data(G):
    for node in tqdm(list(G.nodes())):
        x = G.nodes[node]
        x['important_data'] = {}
        if 'data' in G.nodes[node]:
            if 'text' in x['data']:
                x['important_data']['text'] = x['data']['text']
            else:
                if x['data']['kind'] == 'Listing':
                    node_obj = x['data']['data']['children'][0]['data']
                    x['important_data']['text'] = node_obj['title'] + '\n' + node_obj['selftext']
                else:
                    if 'body' in x['data']['data']:
                        x['important_data']['text'] = x['data']['data']['body']
                    else:
                        x['important_data']['text'] = ''

            if 'created_at' in x['data']:
                x['important_data']['created_at'] = datetime.strptime(x['data']['created_at'], "%a %b %d %H:%M:%S %z %Y")
            else:
                if x['data']['kind'] == 'Listing':
                    x['important_data']['created_at'] = utc.localize(datetime.utcfromtimestamp(x['data']['data']['children'][0]['data']['created_utc']))
                else:
                    if 'created_utc' in x['data']['data']:
                        x['important_data']['created_at'] = utc.localize(datetime.utcfromtimestamp(x['data']['data']['created_utc']))
                    else:
                        x['important_data']['created_at'] = utc.localize(datetime.now())

            if 'id' in x['data']:
                x['important_data']['id'] = x['data']['id']
            else:
                if x['data']['kind'] == 'Listing':
                    x['important_data']['id'] = x['data']['data']['children'][0]['data']['id']
                else:
                    x['important_data']['id'] = x['data']['data']['id']
        else:
            x['important_data']['text'] = ''
            x['important_data']['created_at'] = utc.localize(datetime.now())


def set_embbed(G, model, emb_cache):
    with torch.no_grad():
        for node in tqdm(list(G.nodes())):
            text = G.nodes[node]['important_data']['text']
            if node not in emb_cache:
                emb_cache[node] = model.encode([text])[0]
            G.nodes[node]['emb'] = emb_cache[node]


def build_train_data(G_train):
    train_data = {}
    for label in STANCE_LABELS:
        nodes = [G_train.nodes[node] for node in list(G_train.nodes())
                 if 'data' in G_train.nodes[node] and G_train.nodes[node]['label'] == label]
        train_data[label] = sorted(nodes, key=lambda x: x['important_data']['created_at'])
    return train_data


def get_elegible_values(sublist, current_date):
    return [node for node in sublist if node['important_data']['created_at'] < current_date]


def get_previous_data(G, node, current_list):
    predecessors = [pred for pred in G.predecessors(node)]
    if len(predecessors) > 0:
        chosen_pred = random.choice(predecessors)
        current_list.append(chosen_pred)
        current_list = get_previous_data(G, chosen_pred, current_list)
    return current_list


def get_sucessors_data(G, node, current_list):
    successors = [pred for pred in G.successors(node)]
    if len(successors) > 0:
        chosen_pred = random.choice(successors)
        current_list.append(chosen_pred)
        current_list = get_sucessors_data(G, chosen_pred, current_list)
    return current_list


def get_most_similar_index(emb_current, emb_candidates):
    similarity = cosine_similarity(emb_current, emb_candidates)
    sorted_index = np.argsort(similarity[0])
    return sorted_index[-1]


def filter_mentions(text, user_to_id=None, ids_to_name=None):
    user_to_id = user_to_id if user_to_id is not None else {}
    ids_to_name = ids_to_name if ids_to_name is not None else {}
    mentions = re.findall(r'[＠@]([^][\s#<>|{}]+)', text)
    for mention in mentions:
        if mention in user_to_id:
            to_be_replaced = ids_to_name[user_to_id[mention]]
        else:
            to_be_replaced = '[OTHER_USER]'
        text = text.replace('@' + mention, to_be_replaced)
    return text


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


def build_prompt_list(G, node, mode):
    if mode == 'complete':
        predecessors = get_previous_data(G, node, [])
        predecessors.reverse()
        sucessors = get_sucessors_data(G, node, [])
        sucessors.reverse()
        return predecessors + [node] + sucessors
    current_prompt_list = get_previous_data(G, node, [])
    current_prompt_list.reverse()
    if mode == 'first':
        return [current_prompt_list[0]] if len(current_prompt_list) > 0 else []
    return current_prompt_list


def get_expansion(G, train_data, to_classify_node, labels_in_prompt, expand):
    if not expand:
        return []
    expanded_prompt = []
    if len(labels_in_prompt) == 0:
        for missing_label in STANCE_LABELS - labels_in_prompt:
            if 'data' not in G.nodes[to_classify_node]:
                continue
            candidates = get_elegible_values(train_data[missing_label], G.nodes[to_classify_node]['important_data']['created_at'])
            if len(candidates) == 0:
                continue
            emb_candidates = np.array([x['emb'] for x in candidates])
            emb_current = np.array([G.nodes[to_classify_node]['emb']])
            most_similar_index = get_most_similar_index(emb_current, emb_candidates)
            expanded_prompt.append(candidates[most_similar_index])
    return expanded_prompt


def generate_old_prompt(G, train_data, name_mode):
    nodes_prompts = {}
    for to_classify_node in tqdm(list(G.nodes())):
        if G.nodes[to_classify_node]['label'] == 'missing':
            continue
        current_prompt_list = build_prompt_list(G, to_classify_node, 'ancestors')

        user_to_id = {}
        for user_id in current_prompt_list:
            if 'data' in G.nodes[user_id]:
                name = G.nodes[user_id]['important_data']['id']
                user_to_id[name] = user_id

        labels_in_prompt = set()
        for node in current_prompt_list:
            labels_in_prompt.add(G.nodes[node]['label'])

        expanded_prompt = get_expansion(G, train_data, to_classify_node, labels_in_prompt, True)

        prompts = [OLD_PROMPT_TEMPLATE]
        ids_in_conversation = [to_classify_node]
        ids_in_conversation.extend(current_prompt_list)
        for current_node in expanded_prompt:
            ids_in_conversation.append(str(current_node['important_data']['id']))

        ids_to_name = assign_names(ids_in_conversation, name_mode)

        for current_node in expanded_prompt:
            node_id = str(current_node['important_data']['id'])
            string_prompt = ids_to_name[node_id] + ' said "'
            string_prompt += current_node['important_data']['text'] + '"'
            prompts.append(string_prompt)
            prompts.append(ids_to_name[node_id] + ' wants to ' + current_node['label'] + ' the subject')

        previous_user = None
        for current_node in current_prompt_list:
            if not previous_user:
                string_prompt = ids_to_name[current_node] + ' said "'
            else:
                string_prompt = ids_to_name[current_node] + ' answered ' + ids_to_name[previous_user] + ' "'
            if 'data' in G.nodes[current_node]:
                string_prompt += G.nodes[current_node]['important_data']['text'] + '"'
                prompts.append(string_prompt)
                prompts.append(ids_to_name[current_node] + ' wants to ' + G.nodes[current_node]['label'] + ' the subject')
            previous_user = current_node

        if len(current_prompt_list):
            last_node = current_prompt_list[-1]
            string_prompt = ids_to_name[to_classify_node] + ' answered ' + ids_to_name[last_node] + ' "'
        else:
            string_prompt = ids_to_name[to_classify_node] + ' said "'
        string_prompt += G.nodes[to_classify_node]['important_data']['text'] + '"'
        prompts.append(string_prompt)
        prompts.append(f'\nGiven the conversation, what is {ids_to_name[to_classify_node]} stance regarding the news? Think step by step and answer with ONLY one word: support, deny, query or comment.\nAnswer:')

        label = G.nodes[to_classify_node]['label']
        prompt_str = '\n'.join(prompts)
        nodes_prompts[to_classify_node] = {'prompt': filter_mentions(prompt_str, user_to_id=user_to_id, ids_to_name=ids_to_name), 'label': label}
    return nodes_prompts


def generate_new_prompt(G, train_data, prompt_mode, conversation_mode, labels_in_text, expand, split, user_to_id_leftover=None):
    nodes_prompts = {}
    last_user_to_id = user_to_id_leftover
    for to_classify_node in tqdm(list(G.nodes())):
        if G.nodes[to_classify_node]['label'] == 'missing':
            continue
        current_prompt_list = build_prompt_list(G, to_classify_node, conversation_mode)

        first_node = None
        if len(current_prompt_list) == 0:
            first_node = to_classify_node
        else:
            first_node = current_prompt_list[0]

        user_to_id = {}
        if split == 'test':
            for user_id in current_prompt_list:
                if 'data' in G.nodes[user_id]:
                    name = G.nodes[user_id]['important_data']['id']
                    user_to_id[name] = user_id
            last_user_to_id = user_to_id

        labels_in_prompt = set()
        for node in current_prompt_list:
            labels_in_prompt.add(G.nodes[node]['label'])

        expanded_prompt = get_expansion(G, train_data, to_classify_node, labels_in_prompt, expand)

        prompts = []
        ids_in_conversation = [to_classify_node]
        ids_in_conversation.extend(current_prompt_list)
        for current_node in expanded_prompt:
            ids_in_conversation.append(str(current_node['important_data']['id']))

        ids_to_name = assign_names(ids_in_conversation, 'random')

        for current_node in expanded_prompt:
            node_id = str(current_node['important_data']['id'])
            string_prompt = ids_to_name[node_id] + ' said "'
            string_prompt += current_node['important_data']['text'] + '"'
            prompts.append(string_prompt)
            if labels_in_text:
                prompts.append(ids_to_name[node_id] + ' wants to ' + current_node['label'] + ' the subject')

        previous_user = None
        for current_node in current_prompt_list:
            if not previous_user:
                string_prompt = ids_to_name[current_node] + ' said "'
            else:
                string_prompt = ids_to_name[current_node] + ' answered ' + ids_to_name[previous_user] + ' "'
            if 'data' in G.nodes[current_node]:
                string_prompt += G.nodes[current_node]['important_data']['text'] + '"'
                prompts.append(string_prompt)
                if labels_in_text:
                    if split == 'test' and conversation_mode == 'complete' and current_node == to_classify_node:
                        pass
                    else:
                        prompts.append(ids_to_name[current_node] + ' wants to ' + G.nodes[current_node]['label'] + ' the subject')
            previous_user = current_node

        if len(current_prompt_list):
            last_node = current_prompt_list[-1]
            string_prompt = ids_to_name[to_classify_node] + ' answered ' + ids_to_name[last_node] + ' "'
        else:
            string_prompt = ids_to_name[to_classify_node] + ' said "'
        string_prompt += G.nodes[to_classify_node]['important_data']['text'] + '"'
        prompts.append(string_prompt)

        mention_map = last_user_to_id if split == 'train' else user_to_id
        current_message = filter_mentions(G.nodes[to_classify_node]['important_data']['text'], user_to_id=mention_map, ids_to_name=ids_to_name)
        first_message = G.nodes[first_node]['important_data']['text'] if 'important_data' in G.nodes[first_node] else ''
        first_message = filter_mentions(first_message, user_to_id=mention_map, ids_to_name=ids_to_name)
        conversation = filter_mentions('\n'.join(prompts), user_to_id=mention_map, ids_to_name=ids_to_name)

        label = G.nodes[to_classify_node]['label']
        if prompt_mode == 'full':
            prompt_str = NEW_PROMPT_FULL.format(first_message=first_message, conversation=conversation, current_message=current_message)
        elif prompt_mode == 'only_question':
            prompt_str = NEW_PROMPT_ONLY_QUESTION.format(first_message=first_message, current_message=current_message)
        else:
            prompt_str = NEW_PROMPT_FIRST_CURRENT.format(first_message=first_message, current_message=current_message)
        nodes_prompts[to_classify_node] = {'prompt': prompt_str, 'label': label}
    return nodes_prompts, last_user_to_id


def generate_supervised(G, conversation_mode):
    nodes_prompts = {}
    for to_classify_node in tqdm(list(G.nodes())):
        if G.nodes[to_classify_node]['label'] == 'missing':
            continue
        current_prompt_list = build_prompt_list(G, to_classify_node, conversation_mode)

        user_to_id = {}
        for user_id in current_prompt_list:
            if 'data' in G.nodes[user_id]:
                name = G.nodes[user_id]['important_data']['id']
                user_to_id[name] = user_id

        conversation = []
        ids_in_conversation = [to_classify_node]
        ids_in_conversation.extend(current_prompt_list)
        ids_to_name = assign_names(ids_in_conversation, 'random')

        current_node_index = 0
        previous_user = None
        for i, current_node in enumerate(current_prompt_list):
            if not previous_user:
                user_info = ids_to_name[current_node] + ' said "'
            else:
                user_info = ids_to_name[current_node] + ' answered ' + ids_to_name[previous_user] + ' "'
            if 'data' in G.nodes[current_node]:
                message_text = filter_mentions(G.nodes[current_node]['important_data']['text'], user_to_id=user_to_id, ids_to_name=ids_to_name)
                conversation.append({'user_info': user_info, 'message': message_text})
            previous_user = current_node
            if current_node == to_classify_node:
                current_node_index = i

        if len(current_prompt_list):
            last_node = current_prompt_list[-1]
            current_user_info = ids_to_name[to_classify_node] + ' answered ' + ids_to_name[last_node] + ' "'
        else:
            current_user_info = ids_to_name[to_classify_node] + ' said "'
        current_message = filter_mentions(G.nodes[to_classify_node]['important_data']['text'], user_to_id=user_to_id, ids_to_name=ids_to_name)
        conversation.append({'user_info': current_user_info, 'message': current_message})

        label = G.nodes[to_classify_node]['label']
        if conversation_mode == 'complete':
            nodes_prompts[to_classify_node] = {'conversation': conversation, 'label': label, 'message_index': current_node_index}
        else:
            nodes_prompts[to_classify_node] = {'conversation': conversation, 'label': label}
    return nodes_prompts


DATASETS = [
    {'key': 'prompt_eval_2019', 'name': 'Create Prompts - File', 'scope': 'full', 'style': 'old_prompt', 'name_mode': 'random',
     'outputs': ('prompt_eval_2019.json', 'to_train_prompts_2019.json')},
    {'key': 'prompt_eval_2019_fixed_names', 'name': 'Create Prompts - File (Fixed Names)', 'scope': 'full', 'style': 'old_prompt', 'name_mode': 'fixed',
     'outputs': ('prompt_eval_2019_fixed_names.json', 'to_train_prompts_2019_fixed_names.json')},
    {'key': 'prompt_eval_2019_only_twitter', 'name': 'Create Prompts - File (Only Twitter)', 'scope': 'twitter', 'style': 'old_prompt', 'name_mode': 'random',
     'outputs': ('prompt_eval_2019_only_twitter.json', 'to_train_prompts_2019_only_twitter.json')},
    {'key': 'prompt_eval_2019_only_twitter_fixed', 'name': 'Create Prompts - File (Only Twitter and Fixed Names)', 'scope': 'twitter', 'style': 'old_prompt', 'name_mode': 'fixed',
     'outputs': ('prompt_eval_2019_only_twitter_fixed.json', 'to_train_prompts_2019_only_twitter_fixed.json')},
    {'key': 'prompt_eval_2019_new_prompt', 'name': 'Create New Prompt - File', 'scope': 'full', 'style': 'new_prompt', 'prompt_mode': 'full', 'conversation': 'ancestors', 'labels_in_text': True, 'expand': True,
     'outputs': ('prompt_eval_2019_new_prompt.json', 'to_train_prompts_2019_new_prompt.json')},
    {'key': 'prompt_eval_2019_new_prompt_complete', 'name': 'Create New Prompt - File (Complete)', 'scope': 'full', 'style': 'new_prompt', 'prompt_mode': 'full', 'conversation': 'complete', 'labels_in_text': True, 'expand': True,
     'outputs': ('prompt_eval_2019_new_prompt_complete.json', 'to_train_prompts_2019_new_prompt_complete.json')},
    {'key': 'prompt_eval_2019_new_prompt_complete_w_o_label', 'name': 'Create New Prompt - File (Complete WO Label)', 'scope': 'full', 'style': 'new_prompt', 'prompt_mode': 'full', 'conversation': 'complete', 'labels_in_text': False, 'expand': True,
     'outputs': ('prompt_eval_2019_new_prompt_complete_w_o_label.json', 'to_train_prompts_2019_new_prompt_complete_w_o_label.json')},
    {'key': 'prompt_eval_2019_new_prompt_only_question', 'name': 'Create New Prompt - File (Only question)', 'scope': 'full', 'style': 'new_prompt', 'prompt_mode': 'only_question', 'conversation': 'first', 'labels_in_text': False, 'expand': False,
     'outputs': ('prompt_eval_2019_new_prompt_only_question.json', 'to_train_prompts_2019_new_prompt_only_question.json')},
    {'key': 'prompt_eval_2019_new_prompt_only_twitter', 'name': 'Create New Prompt - File (Twitter)', 'scope': 'twitter', 'style': 'new_prompt', 'prompt_mode': 'full', 'conversation': 'ancestors', 'labels_in_text': True, 'expand': True,
     'outputs': ('prompt_eval_2019_new_prompt_only_twitter.json', 'to_train_prompts_2019_new_prompt_only_twitter.json')},
    {'key': 'prompt_eval_2019_new_prompt_twitter_w_o_labels_only_first', 'name': 'Create New Prompt - File (Twitter and WO Labels and Only First)', 'scope': 'twitter', 'style': 'new_prompt', 'prompt_mode': 'first_current', 'conversation': 'first', 'labels_in_text': False, 'expand': False,
     'outputs': ('prompt_eval_2019_new_prompt_twitter_w_o_labels_only_first.json', 'to_train_prompts_2019_new_prompt_twitter_w_o_labels_only_first.json')},
    {'key': 'prompt_eval_2019_new_prompt_twitter_without_labels', 'name': 'Create New Prompt - File (Twitter and Without Labels)', 'scope': 'twitter', 'style': 'new_prompt', 'prompt_mode': 'full', 'conversation': 'ancestors', 'labels_in_text': False, 'expand': True,
     'outputs': ('prompt_eval_2019_new_prompt_twitter_without_labels.json', 'to_train_prompts_2019_new_prompt_twitter_without_labels.json')},
    {'key': 'prompt_eval_2019_new_prompt_w_o_labels_only_first', 'name': 'Create New Prompt - File (WO Labels and Only First)', 'scope': 'full', 'style': 'new_prompt', 'prompt_mode': 'first_current', 'conversation': 'first', 'labels_in_text': False, 'expand': False,
     'outputs': ('prompt_eval_2019_new_prompt_w_o_labels_only_first.json', 'to_train_prompts_2019_new_prompt_w_o_labels_only_first.json')},
    {'key': 'prompt_eval_2019_new_prompt_without_labels', 'name': 'Create New Prompt - File (Without Labels)', 'scope': 'full', 'style': 'new_prompt', 'prompt_mode': 'full', 'conversation': 'ancestors', 'labels_in_text': False, 'expand': True,
     'outputs': ('prompt_eval_2019_new_prompt_without_labels.json', 'to_train_prompts_2019_new_prompt_without_labels.json')},
    {'key': 'supervised_test_data', 'name': 'Create Training File - Supervised Models', 'scope': 'full', 'style': 'supervised', 'conversation': 'ancestors',
     'outputs': ('supervised_test_data.json', 'supervised_training_data.json')},
    {'key': 'supervised_test_data_complete', 'name': 'Create Training File - Supervised Models - Complete Conversation', 'scope': 'full', 'style': 'supervised', 'conversation': 'complete',
     'outputs': ('supervised_test_data_complete.json', 'supervised_training_data_complete.json')},
]


def build_scope(data_root, include_reddit, model, emb_cache):
    G_train, tweet_data_train, G_test, tweet_data_test = build_graphs(data_root, include_reddit)
    labels = load_labels(data_root)
    set_data(G_train, tweet_data_train, labels)
    set_data(G_test, tweet_data_test, labels)
    convert_node_data(G_train)
    convert_node_data(G_test)
    set_embbed(G_train, model, emb_cache)
    set_embbed(G_test, model, emb_cache)
    train_data = build_train_data(G_train)
    return G_train, G_test, train_data


def generate_dataset(ds, scope, output_dir):
    G_train, G_test, train_data = scope
    random.seed(0)
    np.random.seed(0)
    eval_file, train_file = ds['outputs']
    print(f"[{ds['name']}] generating ...")

    if ds['style'] == 'old_prompt':
        nodes_prompts = generate_old_prompt(G_test, train_data, ds['name_mode'])
        nodes_prompts_train = generate_old_prompt(G_train, train_data, ds['name_mode'])
    elif ds['style'] == 'new_prompt':
        nodes_prompts, leftover = generate_new_prompt(G_test, train_data, ds['prompt_mode'], ds['conversation'], ds['labels_in_text'], ds['expand'], 'test')
        nodes_prompts_train, _ = generate_new_prompt(G_train, train_data, ds['prompt_mode'], ds['conversation'], ds['labels_in_text'], ds['expand'], 'train', user_to_id_leftover=leftover)
    else:
        nodes_prompts = generate_supervised(G_test, ds['conversation'])
        nodes_prompts_train = generate_supervised(G_train, ds['conversation'])

    with open(output_dir / eval_file, 'w') as f:
        json.dump(nodes_prompts, f)
    with open(output_dir / train_file, 'w') as f:
        json.dump(nodes_prompts_train, f)
    print(f"[{ds['name']}] wrote {eval_file} ({len(nodes_prompts)} entries) and {train_file} ({len(nodes_prompts_train)} entries)")


def main():
    parser = argparse.ArgumentParser(description='Generate all SemEval 2019 RumourEval stance datasets from the raw data.')
    parser.add_argument('--only', nargs='+', metavar='KEY', help='only generate the given datasets (keys)')
    parser.add_argument('--list', action='store_true', help='list available dataset keys and exit')
    parser.add_argument('--data-dir', help='path to the extracted dataset folder (auto-extracts if omitted)')
    parser.add_argument('--output-dir', default=str(DEFAULT_OUTPUT_DIR), help='where to save the generated datasets')
    args = parser.parse_args()

    if args.list:
        for ds in DATASETS:
            print(f"{ds['key']:55s} {ds['name']}")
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
    scopes = {}
    for ds in selected:
        if ds['scope'] not in scopes:
            include_reddit = ds['scope'] == 'full'
            print(f"Building {'full (twitter+reddit)' if include_reddit else 'twitter-only'} graphs ...")
            scopes[ds['scope']] = build_scope(data_root, include_reddit, model, emb_cache)
        generate_dataset(ds, scopes[ds['scope']], output_dir)

    print("Done.")


if __name__ == '__main__':
    main()
