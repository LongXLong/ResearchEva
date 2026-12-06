"""Read build context as data. Never execute compilers, commands or builds."""
from __future__ import annotations
import posixpath,re,shlex,json

def options(text):
    try:tokens=shlex.split(text)
    except ValueError:return []
    result=[];i=0
    while i<len(tokens):
        token=tokens[i]
        if token in {'-I','-isystem','-iquote','-D','-U','-include'} and i+1<len(tokens):
            result.extend([token,tokens[i+1]]);i+=2;continue
        if token.startswith(('-I','-D','-U','-std=')):result.append(token)
        i+=1
    return [t for t in result if not any(s in t for s in ['$(', '`','${',';'])]

def read_build_context(text,name):
    if name=='compile_commands.json':
        try:rows=json.loads(text)
        except ValueError:return {'error':'invalid_compilation_database'}
        return {'commands':[{'file':r.get('file',''),'directory':r.get('directory',''),
                             'options':options(shlex.join(r['arguments'])) if isinstance(r.get('arguments'),list) else options(r.get('command',''))}
                            for r in rows if isinstance(r,dict)]} if isinstance(rows,list) else {'error':'invalid_compilation_database'}
    normalized=re.sub(r'\\\r?\n',' ',text)
    result={'options':options(normalized),'include_dirs':[]}
    if name=='CMakeLists.txt':
        for match in re.finditer(r'\b(?:include_directories|target_include_directories)\s*\(([^)]*)\)',normalized,re.S):
            words=match[1].split()
            if normalized[match.start():].startswith('target_include_directories'):words=words[1:]
            for word in words:
                if word in {'PUBLIC','PRIVATE','INTERFACE','SYSTEM','BEFORE','AFTER'}:continue
                word=word.strip('"').replace('${CMAKE_CURRENT_SOURCE_DIR}/','').replace('${CMAKE_SOURCE_DIR}/','')
                if not any(c in word for c in '${<>;') and not posixpath.isabs(word):result['include_dirs'].append(word)
    return result

def include_roots(files,path):
    """Nearest declarative project roots; no leaf-name header matching."""
    result=[];parent=posixpath.dirname(path)
    for config,f in files.items():
        data=f.get('native_build_context',{});root=data.get('repository_root','')
        for row in data.get('commands',[]):
            directory=row.get('directory','').replace('\\','/') or posixpath.dirname(config)
            if root and (directory==root or directory.startswith(root+'/')):directory=posixpath.relpath(directory,root)
            if posixpath.isabs(directory) or ':' in directory:continue
            source=row.get('file','').replace('\\','/')
            if root and source.startswith(root+'/'):source=posixpath.relpath(source,root)
            else:source=posixpath.normpath(posixpath.join(directory,source))
            if source!=path:continue
            opts=row.get('options',[])
            for i,t in enumerate(opts):
                value=opts[i+1] if t in {'-I','-isystem','-iquote'} and i+1<len(opts) else t[2:] if t.startswith('-I') else ''
                if not value:continue
                candidate=posixpath.normpath(posixpath.join(directory,value))
                if root and candidate.startswith(root+'/'):candidate=posixpath.relpath(candidate,root)
                if not posixpath.isabs(candidate) and ':' not in candidate and candidate not in result:result.append(candidate)
    while True:
        applicable=[(p,f['native_build_context']) for p,f in files.items()
                    if posixpath.dirname(p)==parent and f.get('native_build_context')]
        for config,data in applicable:
            opts=data.get('options',[])
            roots=list(data.get('include_dirs',[]))
            for i,t in enumerate(opts):
                if t in {'-I','-isystem','-iquote'} and i+1<len(opts):roots.append(opts[i+1])
                elif t.startswith('-I') and len(t)>2:roots.append(t[2:])
            for root in roots:
                if posixpath.isabs(root) or ':' in root or '$' in root:continue
                candidate=posixpath.normpath(posixpath.join(parent,root))
                if candidate!='..' and not candidate.startswith('../') and candidate not in result:result.append(candidate)
        if not parent:break
        parent=posixpath.dirname(parent)
    return result
