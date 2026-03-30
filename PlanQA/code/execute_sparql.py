from SPARQLWrapper import SPARQLWrapper, JSON
import time


configs_path = 'configs/sparql_configs.txt'
with open(configs_path, encoding='utf-8') as f:
    address = f.readline().strip()
    print(f'SPARQL address is: {address}\n\n')
    sparql = SPARQLWrapper(address)





sparql.setReturnFormat(JSON)


def write_log(log, log_file, print_log = False, flush = False):
    log_file.write(log)
    if flush:
        log_file.flush()
    if print_log:
        print(log, end='')


def execute_query(query):
    sparql.setQuery(query)
    ret = sparql.queryAndConvert()
    ret = ret['results']['bindings']

    return ret


def query_with_cache(func, log_file, sparql_cache, *args, **kwargs):
    start_time = time.time()

    func_name = func.__name__
    if func_name not in sparql_cache:
        sparql_cache[func_name] = []

    cached_results = [fact['result'] for fact in sparql_cache[func_name] if (fact['args'] == args and fact['kwargs'] == kwargs)]

    if len(cached_results) > 0:
        result = cached_results[0]
    else:
        result = func(*args, **kwargs)
        sparql_cache[func_name].append({'args': args, 'kwargs': kwargs, 'result': result})

    time_taken = time.time() - start_time
    write_log(f'{func_name} SPARQL time: {time_taken}\n\n', log_file)  

    return result


def id_to_name(id, filter=True):
    if filter:
        if not id.startswith('m.') and not id.startswith('g.'):
            return id

    sparql.setQuery("""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT * WHERE {ns:""" + id + """ ns:type.object.name ?o}"""
    )
    ret = sparql.queryAndConvert()
    names = ret['results']['bindings']
    if len(names) == 0: # handle nameless entities
        return None
    name_list = [name['o']['value'] for name in names if name['o']['xml:lang'] == 'en']
    if len(name_list) == 0: # if there are no english names
        name_list = [name['o']['value'] for name in names]
    return name_list[0]


def ids_to_names_fast(ids):
    id_name_dict = {}
    ids_to_query = []
    
    for id in ids: # filter IDs
        if not id.startswith('m.') and not id.startswith('g.'):
            id_name_dict[id] = id
        else:
            ids_to_query.append(id)


    batch_size = 100
    for i in range(0, len(ids_to_query), batch_size):
        batch = ids_to_query[i:i + batch_size]
        set_str = ' '.join([f'ns:{id}' for id in batch])

        query = """
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT * WHERE { VALUES ?id { """ + set_str + " }\n ?id ns:type.object.name ?name}"  

        sparql.setQuery(query)
        ret = sparql.queryAndConvert()
        all_bindings = ret['results']['bindings']

        for id in batch:
            bindings = [b for b in all_bindings if b['id']['value'] == f'http://rdf.freebase.com/ns/{id}']

            if len(bindings) == 0:
                id_name_dict[id] = None
            else:
                name_list = [b['name']['value'] for b in bindings if b['name']['xml:lang'] == 'en']
                if len(name_list) == 0: # if there are no english names
                    name_list = [b['name']['value'] for b in bindings]
                id_name_dict[id] = name_list[0]

    return id_name_dict


def ids_to_names(ids, fast=True):
    if fast:
        return ids_to_names_fast(ids)

    else:
        id_name_dict = {}
        for id in ids:
            id_name_dict[id] = id_to_name(id)

        return id_name_dict


def get_one_hop_facts(input_set, ents_to_exclude=set(), data_type='entity', filter_ents=True, no_literals=True, sparql_cache=dict(), log_file=None):
    facts = dict() # dict with relations as keys and entities as values

    for query_idx in range(2):
        rels = query_with_cache(get_one_hop_rels, log_file, sparql_cache, input_set, query_idx, data_type)
        for rel in rels:
            ents = query_with_cache(get_one_hop_ents, log_file, sparql_cache, input_set, rel['rel_name'], query_idx, data_type)
            if filter_ents:
                ents = ents - ents_to_exclude
                if no_literals:
                    ents = {ent for ent in ents if (ent.startswith('m.') or ent.startswith('g.'))}         
                if ents == set():
                    continue       

            facts[rel['rel_with_dir']] = ents

    return set(facts.keys()), facts


def get_one_hop_rels(input_set, query_idx, data_type='entity'):
    set_str = ' '.join([(f'ns:{id}' if data_type == 'entity' else id) for id in input_set])

    query_0 = """
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?r WHERE { VALUES ?input { """ + set_str + " }\n ?input ?r ?e}" # handle outgoing relations

    query_1 = """
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?r WHERE { VALUES ?input { """ + set_str + " }\n ?e ?r ?input}" # handle incoming relations
    
    queries = [query_0, query_1]
    sparql.setQuery(queries[query_idx])



    ret = sparql.queryAndConvert()
    rels = ret['results']['bindings']
    rels = [x['r']['value'] for x in rels]

    ns = 'http://rdf.freebase.com/ns/'


    rel_dicts = []
    for rel in rels:
        if ns in rel:
            rel_name = rel[len(ns):]
            # rel_with_dir is the representation of the relation with direction (outgoing or incoming)
            if query_idx == 0:
                rel_with_dir = rel_name
            else:
                rel_with_dir = f'Inverse_Of({rel_name})'

            rel_dicts.append({'rel': rel, 'rel_name': rel_name, 'rel_with_dir': rel_with_dir})

    return rel_dicts


def get_one_hop_ents(input_set, rel, query_idx, data_type = 'entity', include_type = False):
    set_str = ' '.join([(f'ns:{id}' if data_type == 'entity' else id) for id in input_set])

    query_0 = """
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?e WHERE { VALUES ?input { """ + set_str + " }\n ?input ns:" + rel + " ?e}" # handle outgoing relations

    query_1 = """
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT DISTINCT ?e WHERE { VALUES ?input { """ + set_str + " }\n ?e ns:" + rel + " ?input}" # handle incoming relations 
    
    queries = [query_0, query_1]
    sparql.setQuery(queries[query_idx])
    

    ret = sparql.queryAndConvert()
    ents = ret['results']['bindings']

    ns = 'http://rdf.freebase.com/ns/'
    new_ents = []
    for ent in ents:
        t = ent['e']['type']
        v = ent['e']['value']

        if v.startswith(ns):
            new_ents.append((t, v[len(ns):]))
        else:
            new_ents.append((t, v))
    if include_type:
        return set(new_ents)
    else:
        return set([x[1] for x in new_ents])


def get_min_max_subset(input_set, rel_list, get_max=True):
    set_str = ' '.join([f'ns:{id}' for id in input_set])

    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?s WHERE { VALUES ?s { """ + set_str + """ }\n"""


    if len(rel_list) == 1:
        if rel_list[0].startswith('Inverse_Of'):
            query += f"""?o ns:{invert_relation(rel_list[0])} ?s .\n"""
        else:
            query += f"""?s ns:{rel_list[0]} ?o .\n"""
    else: # the case where length of rel_list is 2
        if rel_list[0].startswith('Inverse_Of'):
            query += f"""?cvt ns:{invert_relation(rel_list[0])} ?s .\n"""
        else:
            query += f"""?s ns:{rel_list[0]} ?cvt .\n"""

        if rel_list[1].startswith('Inverse_Of'):
            query += f"""?o ns:{invert_relation(rel_list[1])} ?cvt .\n"""
        else:
            query += f"""?cvt ns:{rel_list[1]} ?o .\n"""


    if get_max: # get maximum
        query += "}\nORDER BY DESC(?o)\nLIMIT 1"
    else: # get minimum
        query += "}\nORDER BY ?o\nLIMIT 1"


    sparql.setQuery(query)
    ret = sparql.queryAndConvert()
    ents = ret['results']['bindings']

    ns = 'http://rdf.freebase.com/ns/'
    ents = {ent['s']['value'][len(ns):] for ent in ents}

    return ents
    


def invert_relation(rel):
    if rel.startswith('Inverse_Of'):
        return rel[rel.index('(') + 1: rel.index(')')]
    else:
        return f'Inverse_Of({rel})'


def get_comparison_set_new(step, input_set, rel_list):
    set_str = ' '.join([f'ns:{id}' for id in input_set])

    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?s WHERE { VALUES ?s { """ + set_str + """ }\n"""

    if len(rel_list) == 1:
        if rel_list[0].startswith('Inverse_Of'):
            query += f"""?o ns:{invert_relation(rel_list[0])} ?s .\n"""
        else:
            query += f"""?s ns:{rel_list[0]} ?o .\n"""
    else: # the case where length of rel_list is 2
        if rel_list[0].startswith('Inverse_Of'):
            query += f"""?cvt ns:{invert_relation(rel_list[0])} ?s .\n"""
        else:
            query += f"""?s ns:{rel_list[0]} ?cvt .\n"""

        if rel_list[1].startswith('Inverse_Of'):
            query += f"""?o ns:{invert_relation(rel_list[1])} ?cvt .\n"""
        else:
            query += f"""?cvt ns:{rel_list[1]} ?o .\n"""


    type_to_operator = {'Less Than': '<', 'Less Than Or Equal': '<=', 'Greater Than': '>', 'Greater Than Or Equal': '>=', 'Eqaul To': '='} # dict mapping step types to comparison operators
    operator = type_to_operator[step['type']]
    comp_value = step['comp_value'].split()[0]

    if step['data_type'] in ['date', 'year']:
        comp_value = f'"{comp_value}"^^xsd:dateTime'
        query += f'FILTER (?o {operator} {comp_value})\n' + '}' # may add the 'Equal To' case handling code in the future 

    elif step['data_type'] == 'int':
        query += f'FILTER (xsd:integer(?o) {operator} {comp_value})\n' + '}'

    else: # if data type is float
        if step['type'] == 'Equal To':
            query += f'FILTER (ABS(?o - {comp_value}) < 0.00001)\n' + '}'
        else:
            query += f'FILTER (?o {operator} {comp_value})\n' + '}'


    sparql.setQuery(query)
    ret = sparql.queryAndConvert()
    ents = ret['results']['bindings']

    ns = 'http://rdf.freebase.com/ns/'
    ents = {ent['s']['value'][len(ns):] for ent in ents}

    return ents




def get_one_hop_rels_ents(id_input):

    sparql.setQuery("""
        PREFIX ns: <http://rdf.freebase.com/ns/>
        SELECT * WHERE {ns:""" + id_input + """ ?r ?t}"""
    )
    ret = sparql.queryAndConvert()
    ret = ret['results']['bindings']

    return ret


def get_comparison_set(input_set, rel_list, step_type):
    type_to_operator = {'Less Than': '<', 'Less Than Or Equal': '<=', 'Greater Than': '>', 'Greater Than Or Equal': '>='} # dict mapping step types to comparison operators
    operator = type_to_operator[step_type]

    query = """
    PREFIX ns: <http://rdf.freebase.com/ns/>
    SELECT DISTINCT ?e WHERE {\n"""

    if len(rel_list) == 1:
        query += f"""?e ns:{rel_list[0]} ?o .\n"""
    else: # the case where length of rel_list is 2
        query += f"""?e ns:{rel_list[0]} ?cvt .\n"""
        query += f"""?cvt ns:{rel_list[1]} ?o .\n"""

    query += f'FILTER (?o {operator} {list(input_set)[0]})\n' + '}'

    sparql.setQuery(query)
    ret = sparql.queryAndConvert()
    ents = ret['results']['bindings']

    ns = 'http://rdf.freebase.com/ns/'
    ents = {ent['e']['value'][len(ns):] for ent in ents if ent['e']['value'].startswith(ns)}

    return ents