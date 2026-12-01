use Doog_cfr::mylibs::view;

fn main() {
    let xml_path = "/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml";
    view::view_pyo3(xml_path).unwrap();
    println!("Yes");
}