import random
import copy


EMAIL_DOMAINS = [
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
    "protonmail.com", "company.org", "mail.com"
]


def _generate_email(first_name, last_name):
    """Generate a realistic email address from a person's name."""
    first = first_name.lower()
    last = last_name.lower()
    patterns = [
        f"{first}.{last}",
        f"{first}{last}",
        f"{first[0]}.{last}",
        f"{first}_{last}",
        f"{first}{last[0]}",
        f"{last}.{first}",
    ]
    local_part = random.choice(patterns)
    # sometimes append a number
    if random.random() < 0.3:
        local_part += str(random.randint(1, 99))
    domain = random.choice(EMAIL_DOMAINS)
    return f"{local_part}@{domain}"


def _extract_person_name(tokens, ner_tags, start_idx):
    """Extract full person name starting from a B-PER token."""
    name_tokens = [tokens[start_idx]]
    idx = start_idx + 1
    while idx < len(ner_tags) and ner_tags[idx] == "I-PER":
        name_tokens.append(tokens[idx])
        idx += 1
    return name_tokens, idx


def _find_person_entities(tokens, ner_tags):
    """Find all person entity spans in a sentence."""
    entities = []
    i = 0
    while i < len(ner_tags):
        if ner_tags[i] == "B-PER":
            name_tokens, end_idx = _extract_person_name(tokens, ner_tags, i)
            entities.append({
                "start": i,
                "end": end_idx,
                "name_tokens": name_tokens
            })
            i = end_idx
        else:
            i += 1
    return entities


def inject_emails_into_entry(entry):
    """Inject a synthetic email after one person entity in the entry.

    Inserts the email in parentheses after the person name:
        ... Brad Wilk ( brad.wilk@gmail.com ) ...
    """
    tokens = list(entry["tokens"])
    ner_tags = list(entry["ner_tags"])

    entities = _find_person_entities(tokens, ner_tags)
    if not entities:
        return None

    # pick one person entity to attach an email to
    entity = random.choice(entities)
    name_tokens = entity["name_tokens"]

    # need at least first and last name to generate a realistic email
    if len(name_tokens) < 2:
        first_name = name_tokens[0]
        last_name = name_tokens[0]
    else:
        first_name = name_tokens[0]
        last_name = name_tokens[-1]

    email = _generate_email(first_name, last_name)
    insert_pos = entity["end"]

    # insert: ( email )
    email_tokens = ["(", email, ")"]
    email_tags = ["O", "B-EMAIL", "O"]

    new_tokens = tokens[:insert_pos] + email_tokens + tokens[insert_pos:]
    new_tags = ner_tags[:insert_pos] + email_tags + ner_tags[insert_pos:]

    new_entry = copy.deepcopy(entry)
    new_entry["tokens"] = new_tokens
    new_entry["ner_tags"] = new_tags
    new_entry["sequence"] = " ".join(new_tokens)

    return new_entry


def inject_emails(data, injection_rate=0.20, seed=42):
    """Inject synthetic emails into a fraction of entries that contain person names.

    Only modifies entries that have at least one B-PER entity.
    Returns a new list with modified + unmodified entries in original order.
    """
    random.seed(seed)

    # find entries that have person names
    per_indices = [
        i for i, entry in enumerate(data)
        if "B-PER" in entry["ner_tags"]
    ]

    num_to_inject = int(len(per_indices) * injection_rate)
    selected = set(random.sample(per_indices, min(num_to_inject, len(per_indices))))

    result = []
    injected_count = 0
    for i, entry in enumerate(data):
        if i in selected:
            modified = inject_emails_into_entry(entry)
            if modified is not None:
                result.append(modified)
                injected_count += 1
            else:
                result.append(copy.deepcopy(entry))
        else:
            result.append(copy.deepcopy(entry))

    print(f"  Injected emails into {injected_count}/{len(data)} entries "
          f"({injected_count/len(data)*100:.1f}%)")

    return result
