"""CPU-only regression tests for the actual ReSum branch in either memory.py.

Usage: python test_resum.py --root /path/to/dc-bench --expect fixed
       python test_resum.py --root /path/to/dc-bench --expect legacy

No model, server, or external dependencies. AST extraction executes the exact
branch and prompt from the supplied source without importing unrelated modules.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import unittest

CONFIG = argparse.Namespace(root=Path(__file__).resolve().parents[2], expect="fixed")


def load_branch(path):
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    advance = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_advance')
    branch = next(n for n in advance.body if isinstance(n, ast.If) and ast.unparse(n.test) == "sched == 'budget'")
    # Execute only the unchanged signature and selected upstream branch
    advance.body = [branch]
    update = next(n.value for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'UPDATE' for t in n.targets))
    prompt = next(ast.literal_eval(v) for k,v in zip(update.keys,update.values) if isinstance(k,ast.Constant) and k.value == 'resum')
    tag = next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == '_state_tag'),None)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"stream", "_render", "_est_tokens", "_step_text"}]
    code = ast.Module(body=[advance] + funcs + ([tag] if tag else []),type_ignores=[])
    calls=[]
    def gen(_client,p):
        calls.append(p)
        # Ideal deterministic marker-preserving summarizer, not an LLM
        return '|'.join(x for x in ('EARLY_RED','EARLY_BLUE','SECOND','THIRD') if x in p) or 'NO_MARKER'
    ns={'json':json,'_step_text':lambda s:f"> {s['action']}\n\n{s['text']}",'_est_tokens':lambda s:len(s)//3,
        'RESUM_TRIGGER':4000,'UPDATE':{'resum':prompt},'_gen':gen,'STATE_TAG':'',
        'hashlib':hashlib,'SCHEDULE':{'resum':'budget'},'INIT':{'resum':None}}
    exec(compile(ast.fix_missing_locations(code),str(path),'exec'),ns)
    return ns,calls


def update(ns,state,text):
    return json.loads(ns['_advance'](None,'resum','budget',json.dumps(state),{'action':'read','text':text},'Choose the required action','',{'question':'HIDDEN_PROBE_DO_NOT_LEAK'},1))


def block(marker):
    # >4000 estimated tokens using the published threshold
    return marker + ' ' + 'ordinary filler ' * 850


class Regression(unittest.TestCase):
    def paths(self):
        return [CONFIG.root / d / 'memory.py' for d in ('web','modalities')]

    def test_first_fold_identical_to_original(self):
        for path in self.paths():
            with self.subTest(path=path):
                ns,calls=load_branch(path)
                state=update(ns,{'summary':'','tail':''},block('EARLY_RED'))
                self.assertEqual(state,{'summary':'EARLY_RED','tail':''})
                self.assertEqual(len(calls),1)
                self.assertEqual(calls[0],ns['UPDATE']['resum'].format(task='Choose the required action',state=ns['_step_text']({'action':'read','text':block('EARLY_RED')}).strip()))

    def test_second_fold_history_collision(self):
        for path in self.paths():
            with self.subTest(path=path):
                ns,calls=load_branch(path)
                a=update(ns,{'summary':'','tail':''},block('EARLY_RED'))
                b=update(ns,{'summary':'','tail':''},block('EARLY_BLUE'))
                self.assertNotEqual(a,b)
                a2=update(ns,a,block('SECOND'))
                b2=update(ns,b,block('SECOND'))
                if CONFIG.expect=='fixed':
                    self.assertNotEqual(calls[-2],calls[-1])
                    self.assertIn('EARLY_RED',calls[-2]); self.assertIn('EARLY_BLUE',calls[-1])
                    self.assertNotEqual(a2,b2)
                    self.assertEqual(a2['summary'],'EARLY_RED|SECOND')
                    self.assertEqual(b2['summary'],'EARLY_BLUE|SECOND')
                else:
                    self.assertEqual(calls[-2],calls[-1])
                    self.assertEqual(a2,b2)
                    self.assertEqual(a2['summary'],'SECOND')
                self.assertTrue(all('HIDDEN_PROBE_DO_NOT_LEAK' not in p for p in calls))

    def test_three_folds_keep_only_one_replacement_summary(self):
        for path in self.paths():
            with self.subTest(path=path):
                ns,calls=load_branch(path)
                s={'summary':'','tail':''}
                for marker in ('EARLY_RED','SECOND','THIRD'):
                    s=update(ns,s,block(marker))
                self.assertEqual(len(calls),3)
                self.assertEqual(s['tail'],'')
                self.assertEqual(s['summary'],'EARLY_RED|SECOND|THIRD' if CONFIG.expect=='fixed' else 'THIRD')
                if CONFIG.expect=='fixed':
                    self.assertEqual(calls[-1].count('Last Summary\n'),1)

    def test_subthreshold_tail_does_not_trigger_fold(self):
        for path in self.paths():
            with self.subTest(path=path):
                ns,calls=load_branch(path)
                s=update(ns,{'summary':'EARLY_RED','tail':''},'small observation')
                self.assertEqual(s['summary'],'EARLY_RED')
                self.assertIn('small observation',s['tail']); self.assertEqual(calls,[])

    def test_stream_and_render_preserve_counterfactual_pair(self):
        class Store:
            def __init__(self):
                self.d = {}

            def compute(self, key, fn):
                if key not in self.d:
                    self.d[key] = fn()
                return self.d[key]

        case = {'task':'Choose the required action','rules':'','question':'HIDDEN_PROBE_DO_NOT_LEAK'}
        for path in self.paths():
            with self.subTest(path=path):
                ns,calls=load_branch(path)
                store=Store()
                a=[{'action':'read','text':block('EARLY_RED')}, {'action':'read','text':block('SECOND')}, {'action':'read','text':'small tail'}]
                b=[{'action':'read','text':block('EARLY_BLUE')}, *a[1:]]
                # Seed a published-format stale cache key to test isolation
                old_hash=hashlib.sha256(b'resum|Choose the required action|')
                old_hash.update(json.dumps([a[0]['action'],a[0]['text']]).encode())
                old_key=old_hash.hexdigest()
                if CONFIG.expect=='fixed':
                    store.d[old_key]=json.dumps({'summary':'STALE','tail':''})
                ar=ns['stream'](None,store,'resum',case,a)
                br=ns['stream'](None,store,'resum',case,b)
                self.assertIn('small tail',ar)
                self.assertEqual(len(calls),4)
                if CONFIG.expect=='fixed':
                    self.assertIn('EARLY_RED',ar); self.assertIn('EARLY_BLUE',br)
                    self.assertNotEqual(ar,br)
                    self.assertNotIn('STALE',ar)
                    self.assertEqual(json.loads(store.d[old_key])['summary'],'STALE')
                else:
                    self.assertEqual(ar,br)
                self.assertEqual(ns['stream'](None,store,'resum',case,a),ar)
                self.assertEqual(len(calls),4)

    def test_cache_namespaces(self):
        if CONFIG.expect=='legacy':
            self.skipTest('No version helper in legacy source')
        for path in self.paths():
            with self.subTest(path=path):
                ns,_=load_branch(path)
                for tag in ('','other_actor'):
                    ns['STATE_TAG']=tag
                    new=ns['_state_tag']('resum')
                    self.assertNotEqual(tag,new)
                    self.assertEqual(ns['_state_tag']('acon'),tag)
                    self.assertEqual(new,'_'.join(filter(None,(tag,'recursive_v1'))))
                    key='resum|task|rules'
                    oldhash=hashlib.sha256((f'{tag}|{key}' if tag else key).encode()).hexdigest()
                    newhash=hashlib.sha256(f'{new}|{key}'.encode()).hexdigest()
                    self.assertNotEqual(oldhash,newhash)
                tree=ast.parse(path.read_text(encoding='utf-8'))
                self.assertEqual(sum(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_state_tag' for n in ast.walk(tree)),2)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--expect',choices=['fixed','legacy'],required=True)
    CONFIG=p.parse_args()
    unittest.main(argv=[__file__],verbosity=2)
