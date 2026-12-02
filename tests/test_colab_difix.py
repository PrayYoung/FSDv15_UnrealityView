import io,tarfile
import pytest
from tools.colab_difix_pilot import Parts,extract_return


def test_bounded_parts_reconstruct_exact_stream(tmp_path):
    data=bytes(range(251))*100;writer=Parts(tmp_path,size=4096)
    writer.write(data[:13]);writer.write(data[13:]);writer.close()
    assert b''.join(p.read_bytes() for p in writer.paths)==data
    assert all(p.stat().st_size<=4096 for p in writer.paths)
    import hashlib
    assert writer.digest.hexdigest()==hashlib.sha256(data).hexdigest() and writer.total==len(data)


def test_return_extraction_rejects_links_and_traversal(tmp_path):
    for name,link in (('../bad',False),('difix_taesd_return/bad',True),('/absolute',False)):
        archive=tmp_path/'return.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            member=tarfile.TarInfo(name);member.size=0
            if link:member.type=tarfile.SYMTYPE;member.linkname='/etc/passwd'
            tar.addfile(member,io.BytesIO(b''))
        with pytest.raises(ValueError,match='Unsafe'):extract_return(archive,tmp_path/'out')


def test_valid_return_extraction(tmp_path):
    archive=tmp_path/'return.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        member=tarfile.TarInfo('difix_taesd_return/summary.json');data=b'{}';member.size=len(data);tar.addfile(member,io.BytesIO(data))
    root=extract_return(archive,tmp_path/'out')
    assert (root/'summary.json').read_bytes()==b'{}'
