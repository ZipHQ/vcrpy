"""Stubs for advocate"""

from advocate.connection import ValidatingHTTPConnection, ValidatingHTTPSConnection

from ..stubs import VCRHTTPConnection, VCRHTTPSConnection

# advocate's pools subclass urllib3's and set their own ``ConnectionCls``, which
# shadows the one vcrpy patches on the base pools. Wrapping advocate's validating
# connections as the real connection keeps its SSRF checks on every real send.


class VCRAdvocateHTTPConnection(VCRHTTPConnection, ValidatingHTTPConnection):
    _baseclass = ValidatingHTTPConnection


class VCRAdvocateHTTPSConnection(VCRHTTPSConnection, ValidatingHTTPSConnection):
    _baseclass = ValidatingHTTPSConnection
