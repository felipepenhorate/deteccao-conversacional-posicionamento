#!/usr/bin/env python3
import argparse
import copy
import json
import random
import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

random.seed(0)
np.random.seed(0)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "Datasets" / "Stanceosaurus"

STANCE_LABELS = {'Supporting', 'Refuting', 'Querying', 'Discussing', 'Irrelevant'}

POSSIBLE_NAMES = ['John', 'Paul', 'Lily', 'Noah', 'Olivia', 'James', 'Lucas', 'Emma', 'Amelia', 'Henry', 'Liam', 'Charlotte', 'Elijah', 'Ava', 'William', 'Sophia', 'Benjamin', 'Isabella', 'Mia', 'Evelyn', 'Theodore', 'Harper', 'Michael', 'Elizabeth', 'Robert', 'David', 'Jonathan', 'Kathleen', 'Nathan', 'Helen', 'Douglas', 'Christina',
                  'Douglas', 'Christina', 'Peter', 'Joan', 'Judith', 'Kyle', 'Ruth', 'Ethan', 'Hannah', 'Christian', 'Evelyn', 'Jeremy', 'Andrea', 'Keith', 'Virginia', 'Austin', 'Megan', 'Sean', 'Cheryl', 'Roger', 'Jacqueline', 'Terry', 'Madison', 'Walter', 'Sophia', 'Dylan', 'Abigail', 'Gerald', 'Teresa', 'Carl', 'Isabella', 'Jordan', 'Sara']

POSSIBLE_NAMES = list(set(POSSIBLE_NAMES))

LANGUAGE_EXCELS = {
    'english': ('English - train data.xlsx', 'English - dev data.xlsx', 'English - test data.xlsx'),
    'arabic': ('Arabic data.xlsx',),
    'russian': ('Russian data.xlsx',),
}

NEWS_PROMPT_TEMPLATE = """You are an evaluator who needs to evaluate a conversation about a news in Twitter. This news needs to be checked whether it is a fake news or not. Your job is to decide if the current tweet is Supporting, Refuting, Querying, Discussing or is Irrelevant about the subject of the news. You need to only complete with one of the following stance: Supporting, Refuting, Querying, Discussing or Irrelevant. 

When an user support that the news is true, they NEED to be classified as 'Supporting'. This can be show by it's own messages or when the user is in favor of an user that supports the news.
When an user questions the validity of the news, consider it a lie or asks for other users to refute it, they NEED to be classified as 'Refuting'. This can be show by it's own messages or when the user is in favor of an user that denies the news.
When an user is asking about new information regarding the news, they NEED to be classified as 'Querying'.
When the user does not adds more information about the news or is not in favor or against other user, they NEED to be classified as 'Discussing'.
When the user is talking about something that is irrelevant to the conversation, they NEED to be classified as 'Irrelevant'.

Conversation:"""

CLAIM_PROMPT_TEMPLATE = """You are an evaluator who needs to evaluate a conversation about a claim in Twitter. This claim needs to be checked whether it is a fake information or not. Your job is to decide if the current tweet is Supporting, Refuting, Querying, Discussing or is Irrelevant about the subject of the claim. You need to only complete with one of the following stance: Supporting, Refuting, Querying, Discussing or Irrelevant. 

When an user support that the claim is true, they NEED to be classified as 'Supporting'. This can be show by it's own messages or when the user is in favor of an user that supports the claim.
When an user questions the validity of the claim, consider it a lie or asks for other users to refute it, they NEED to be classified as 'Refuting'. This can be show by it's own messages or when the user is in favor of an user that denies the claim.
When an user is asking about new information regarding the claim, they NEED to be classified as 'Querying'.
When the user does not adds more information about the claim or is not in favor or against other user, they NEED to be classified as 'Discussing'.
When the user is talking about something that is irrelevant to the conversation, they NEED to be classified as 'Irrelevant'.

The claim being discussed is the following "{claim}"

Conversation:"""

CLAIM_ONLY_FIRST_PROMPT_TEMPLATE = """You are an evaluator who needs to evaluate a message about a claim in Twitter. This claim needs to be checked whether it is a fake information or not. Your job is to decide if the current tweet is Supporting, Refuting, Querying, Discussing or is Irrelevant about the subject of the claim. You need to only complete with one of the following stance: Supporting, Refuting, Querying, Discussing or Irrelevant. 

When an user support that the claim is true, they NEED to be classified as 'Supporting'. This can be show by it's own messages or when the user is in favor of an user that supports the claim.
When an user questions the validity of the claim, consider it a lie or asks for other users to refute it, they NEED to be classified as 'Refuting'. This can be show by it's own messages or when the user is in favor of an user that denies the claim.
When an user is asking about new information regarding the claim, they NEED to be classified as 'Querying'.
When the user does not adds more information about the claim or is not in favor or against other user, they NEED to be classified as 'Discussing'.
When the user is talking about something that is irrelevant to the claim, they NEED to be classified as 'Irrelevant'.

The claim being discussed is the following "{claim}"

Current Message:"""

CLAIM_EVAL_QUESTION = '\nGiven the conversation, what is {name} stance regarding to the claim? Think step by step and answer with ONLY one word: Supporting, Refuting, Querying, Discussing or Irrelevant.\nAnswer:'

CLAIM_TRAIN_QUESTION = '\nGiven the conversation, what is {name} stance regarding the claim? Think step by step and answer with ONLY one word: Supporting, Refuting, Querying, Discussing or Irrelevant.\nAnswer:'


def ensure_dataset(data_dir, required_excels):
    root = Path(data_dir)
    missing = [name for name in required_excels if not (root / name).is_file()]
    if missing:
        sys.exit(f"Data not found at {root}. Missing Excel file(s): {', '.join(missing)}.\n"
                 "The raw Stanceosaurus data is not shipped with this repository and needs to be generated by you:\n"
                 "1. Clone https://github.com/JonathanQZheng/Stanceosaurus\n"
                 "2. Fill in a valid Twitter API key in add_text_back.py and run it to fetch the tweet texts\n"
                 "3. Consolidate the resulting JSON threads into Excel files with the columns\n"
                 "   (id, text, stance, leaning, reply_to, claim, source), following the example files\n"
                 "   in this folder (or in your --data-dir)\n"
                 "4. Run this script again")
    return root


def load_graph(df):
    G = nx.DiGraph()
    for i, row in df.iterrows():
        row_id = row['id']
        row = row.to_dict()
        row['label'] = row['stance']
        G.add_node(row_id, **row)
    for i, row in df.iterrows():
        row_id = row['id']
        reply_to_id = row['reply_to']
        if reply_to_id == '':
            continue
        if reply_to_id in G:
            G.add_edge(row_id, reply_to_id)
    return G


def build_graphs(data_root, languages):
    graphs = {}
    for language in languages:
        files = LANGUAGE_EXCELS[language]
        if language == 'english':
            df_train = pd.read_excel(data_root / files[0], dtype=str).fillna(value='')
            df_dev = pd.read_excel(data_root / files[1], dtype=str).fillna(value='')
            df_test = pd.read_excel(data_root / files[2], dtype=str).fillna(value='')
            df_combined = pd.concat([df_train, df_dev], ignore_index=True)
            graphs[language] = (load_graph(df_combined), load_graph(df_test))
        else:
            df_language = pd.read_excel(data_root / files[0], dtype=str).fillna(value='')
            graphs[language] = (None, load_graph(df_language))
    return graphs


def get_previous_data(G, node, current_list):
    predecessors = [pred for pred in G.predecessors(node)]
    if len(predecessors) > 0:
        chosen_pred = random.choice(predecessors)
        current_list.append(chosen_pred)
        current_list = get_previous_data(G, chosen_pred, current_list)
    return current_list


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


def generate_news_prompt(G, name_mode, include_conversation, limit):
    nodes_prompts = {}
    for to_classify_node in tqdm(list(G.nodes())):
        if G.nodes[to_classify_node]['label'] == 'missing':
            continue
        current_prompt_list = get_previous_data(G, to_classify_node, [])
        current_prompt_list.reverse()
        if len(current_prompt_list) > limit:
            current_prompt_list = [current_prompt_list[0]] + current_prompt_list[-(limit - 1):]

        user_to_id = {}
        if include_conversation:
            for user_id in current_prompt_list:
                name = G.nodes[user_id]['id']
                user_to_id[name] = user_id

        prompts = [NEWS_PROMPT_TEMPLATE]
        ids_in_conversation = [to_classify_node]
        ids_in_conversation.extend(current_prompt_list)

        ids_to_name = assign_names(ids_in_conversation, name_mode)

        previous_user = None
        for current_node in current_prompt_list:
            if not previous_user:
                string_prompt = ids_to_name[current_node] + ' said "'
            else:
                string_prompt = ids_to_name[current_node] + ' answered ' + ids_to_name[previous_user] + ' "'
            if include_conversation:
                string_prompt += G.nodes[current_node]['text'] + '"'
                prompts.append(string_prompt)
                prompts.append(ids_to_name[current_node] + ' wants to ' + G.nodes[current_node]['label'] + ' the subject')
            previous_user = current_node

        if len(current_prompt_list):
            last_node = current_prompt_list[-1]
            string_prompt = ids_to_name[to_classify_node] + ' answered ' + ids_to_name[last_node] + ' "'
        else:
            string_prompt = ids_to_name[to_classify_node] + ' said "'
        string_prompt += G.nodes[to_classify_node]['text'] + '"'
        prompts.append(string_prompt)
        prompts.append(f'\nGiven the conversation, what is {ids_to_name[to_classify_node]} stance regarding the news? Think step by step and answer with ONLY one word: Supporting, Refuting, Querying, Discussing or Irrelevant.\nAnswer:')

        label = G.nodes[to_classify_node]['label']
        prompt_str = '\n'.join(prompts)
        nodes_prompts[to_classify_node] = {'prompt': filter_mentions(prompt_str, user_to_id=user_to_id, ids_to_name=ids_to_name), 'label': label}
    return nodes_prompts


def generate_claim_prompt(G, name_mode, limit, final_question=CLAIM_EVAL_QUESTION):
    nodes_prompts = {}
    for to_classify_node in tqdm(list(G.nodes())):
        if G.nodes[to_classify_node]['label'] == 'missing':
            continue
        current_prompt_list = get_previous_data(G, to_classify_node, [])
        current_prompt_list.reverse()
        if len(current_prompt_list) > limit:
            current_prompt_list = [current_prompt_list[0]] + current_prompt_list[-limit:]

        user_to_id = {}
        for user_id in current_prompt_list:
            name = G.nodes[user_id]['id']
            user_to_id[name] = user_id

        prompts = [CLAIM_PROMPT_TEMPLATE.format(claim=G.nodes[to_classify_node]['claim'])]
        ids_in_conversation = [to_classify_node]
        ids_in_conversation.extend(current_prompt_list)

        ids_to_name = assign_names(ids_in_conversation, name_mode)

        previous_user = None
        for current_node in current_prompt_list:
            if not previous_user:
                string_prompt = ids_to_name[current_node] + ' said "'
            else:
                string_prompt = ids_to_name[current_node] + ' answered ' + ids_to_name[previous_user] + ' "'
            string_prompt += G.nodes[current_node]['text'] + '"'
            prompts.append(string_prompt)
            prompts.append(ids_to_name[current_node] + ' wants to ' + G.nodes[current_node]['label'] + ' the subject')
            previous_user = current_node

        if len(current_prompt_list):
            last_node = current_prompt_list[-1]
            string_prompt = ids_to_name[to_classify_node] + ' answered ' + ids_to_name[last_node] + ' "'
        else:
            string_prompt = ids_to_name[to_classify_node] + ' said "'
        string_prompt += G.nodes[to_classify_node]['text'] + '"'
        prompts.append(string_prompt)
        prompts.append(final_question.format(name=ids_to_name[to_classify_node]))

        label = G.nodes[to_classify_node]['label']
        prompt_str = '\n'.join(prompts)
        nodes_prompts[to_classify_node] = {'prompt': filter_mentions(prompt_str, user_to_id=user_to_id, ids_to_name=ids_to_name), 'label': label}
    return nodes_prompts


def generate_claim_only_first_prompt(G, filter_mentions_output):
    nodes_prompts = {}
    for to_classify_node in tqdm(list(G.nodes())):
        if G.nodes[to_classify_node]['label'] == 'missing':
            continue

        prompts = [CLAIM_ONLY_FIRST_PROMPT_TEMPLATE.format(claim=G.nodes[to_classify_node]['claim'])]

        string_prompt = G.nodes[to_classify_node]['text'] + '"'
        prompts.append(string_prompt)
        prompts.append(f'\nGiven the current message, what is its stance regarding to the claim? Think step by step and answer with ONLY one word: Supporting, Refuting, Querying, Discussing or Irrelevant.\nAnswer:')

        label = G.nodes[to_classify_node]['label']
        prompt_str = '\n'.join(prompts)
        if filter_mentions_output:
            prompt_str = filter_mentions(prompt_str)
        nodes_prompts[to_classify_node] = {'prompt': prompt_str, 'label': label}
    return nodes_prompts


DATASETS = [
    {'key': 'prompt_eval_stanceosaurus', 'name': 'Create Prompts - File', 'language': 'english', 'style': 'news', 'name_mode': 'random', 'include_conversation': False, 'limit': 50,
     'outputs': ('prompt_eval_stanceosaurus.json', 'to_train_prompts_stanceosaurus.json')},
    {'key': 'prompt_eval_stanceosaurus_fixed_names', 'name': 'Create Prompts - File (Fixed Names)', 'language': 'english', 'style': 'news', 'name_mode': 'fixed', 'include_conversation': False, 'limit': 50,
     'outputs': ('prompt_eval_stanceosaurus_fixed.json', 'to_train_prompts_stanceosaurus_fixed.json')},
    {'key': 'prompt_eval_stanceosaurus_arabic', 'name': 'Create Prompts - Other Language (Arabic)', 'language': 'arabic', 'style': 'news', 'name_mode': 'random', 'include_conversation': True, 'limit': 50,
     'outputs': ('prompt_eval_stanceosaurus_arabic.json', None)},
    {'key': 'prompt_eval_stanceosaurus_claim', 'name': 'Create Prompts With Claim', 'language': 'english', 'style': 'claim', 'name_mode': 'random', 'limit': 25,
     'outputs': ('prompt_eval_stanceosaurus_claim.json', 'to_train_prompts_stanceosaurus_claim.json')},
    {'key': 'prompt_eval_stanceosaurus_claim_only_first', 'name': 'Create Prompts With Claim (Only First)', 'language': 'english', 'style': 'claim_only_first',
     'outputs': ('prompt_eval_stanceosaurus_claim_only_first.json', 'to_train_prompts_stanceosaurus_claim_only_first.json')},
    {'key': 'prompt_eval_stanceosaurus_claim_russian', 'name': 'Create Prompts With Claim - Other Language (Russian)', 'language': 'russian', 'style': 'claim', 'name_mode': 'random', 'limit': 25,
     'outputs': ('prompt_eval_stanceosaurus_claim_russian.json', None)},
    {'key': 'prompt_eval_stanceosaurus_claim_arabic_only_first', 'name': 'Create Prompts With Claim - Only First Language (Arabic)', 'language': 'arabic', 'style': 'claim_only_first',
     'outputs': ('prompt_eval_stanceosaurus_claim_arabic_only_first.json', None)},
]


def generate_dataset(ds, graphs, output_dir):
    G_train, G_test = graphs[ds['language']]
    eval_file, train_file = ds['outputs']
    print(f"[{ds['name']}] generating ...")

    random.seed(0)
    np.random.seed(0)

    if ds['style'] == 'news':
        nodes_prompts = generate_news_prompt(G_test, ds['name_mode'], ds['include_conversation'], ds['limit'])
    elif ds['style'] == 'claim':
        nodes_prompts = generate_claim_prompt(G_test, ds['name_mode'], ds['limit'])
    else:
        nodes_prompts = generate_claim_only_first_prompt(G_test, filter_mentions_output=False)

    with open(output_dir / eval_file, 'w') as f:
        json.dump(nodes_prompts, f)

    if train_file is not None:
        if ds['style'] == 'news':
            nodes_prompts_train = generate_news_prompt(G_train, ds['name_mode'], ds['include_conversation'], ds['limit'])
        elif ds['style'] == 'claim':
            nodes_prompts_train = generate_claim_prompt(G_train, ds['name_mode'], ds['limit'], final_question=CLAIM_TRAIN_QUESTION)
        else:
            nodes_prompts_train = generate_claim_only_first_prompt(G_train, filter_mentions_output=True)
        with open(output_dir / train_file, 'w') as f:
            json.dump(nodes_prompts_train, f)
        print(f"[{ds['name']}] wrote {eval_file} ({len(nodes_prompts)} entries) and {train_file} ({len(nodes_prompts_train)} entries)")
    else:
        print(f"[{ds['name']}] wrote {eval_file} ({len(nodes_prompts)} entries)")


def main():
    parser = argparse.ArgumentParser(description='Generate all Stanceosaurus stance datasets from the raw Excel files.')
    parser.add_argument('--only', nargs='+', metavar='KEY', help='only generate the given datasets (keys)')
    parser.add_argument('--list', action='store_true', help='list available dataset keys and exit')
    parser.add_argument('--data-dir', default=str(SCRIPT_DIR), help='folder containing the Stanceosaurus excel files (default: this folder)')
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

    required = set()
    for ds in selected:
        required.update(LANGUAGE_EXCELS[ds['language']])
    data_root = ensure_dataset(args.data_dir, sorted(required))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data root: {data_root}")
    print(f"Output dir: {output_dir}")

    languages = {ds['language'] for ds in selected}
    graphs = build_graphs(data_root, languages)
    for ds in selected:
        generate_dataset(ds, graphs, output_dir)

    print("Done.")


if __name__ == '__main__':
    main()
