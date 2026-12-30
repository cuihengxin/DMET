import ast
from pyscf import gto

def load_basis(basis):
    # 兼容旧输入中的 gto.basis.parse(...) 和 gto.basis.load(...)
    if not isinstance(basis, dict):
        return basis
    result = basis.copy()
    for atom, value in basis.items():
        if not isinstance(value, str) or not value.startswith(('gto.', 'bse.', 'basis.')):
            continue
        import basis_set_exchange as bse
        functions = {'gto.basis.parse': gto.basis.parse, 'gto.basis.load': gto.basis.load,
                     'basis.parse': gto.basis.parse, 'basis.load': gto.basis.load,
                     'bse.get_basis': bse.get_basis}
        def basis_value(node):
            if not isinstance(node, ast.Call):
                return ast.literal_eval(node)
            func = functions[ast.unparse(node.func)]
            args = [basis_value(arg) for arg in node.args]
            kwargs = {kw.arg: basis_value(kw.value) for kw in node.keywords}
            return func(*args, **kwargs)

        result[atom] = basis_value(ast.parse(value, mode='eval').body)
    return result


