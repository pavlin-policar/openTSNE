//! The bases against those of the C, on the C's proxy points.
use h2pack::{Aabb, Kernel, Tree, bases};
use h2pack_reference::{Reference, Settings, generate_proxy_file, root_box};

mod common;
use common::{Random, norm, relative_error, split};

fn compare<const D: usize>(dof: f64, tolerance: f64, path: &std::path::Path) {
    let points = Random(5).clusters(20_000, D, 10, 24.0, 6.0);
    let root = root_box(D, &points, Some(path));
    let settings = Settings { max_points: 100, min_width: 1e-6, dof, tolerance, threads: 4 };
    let mut c = Reference::partition(D, &points, &root, settings);
    c.proxies(path);
    c.build();

    let bounds = Aabb { corner: root[..D].try_into().unwrap(), width: root[D..].try_into().unwrap() };
    let tree = Tree::<D>::new(split(&points), bounds, 100, 1e-6);
    let proxies: Vec<_> = (0..tree.levels.len()).map(|level| c.proxy_points(level).data).collect();
    let proxies: Vec<_> = proxies.iter().map(|data| split::<D>(data)).collect();
    let ours = bases(&tree, Kernel::new(dof), tolerance, &proxies);

    // Where the rows left over are equally large to rounding, the order they are found in
    // can differ, and with it the skeleton. Nodes above then start from other points
    let (mut same, mut nodes, mut worst) = (0, 0, 0.0f64);
    let (mut rank, mut c_rank) = (0, 0);
    for (i, basis) in ours.iter().enumerate() {
        let expected = c.basis(i);
        assert_eq!(expected.ncol > 0, basis.rank() > 0);
        if expected.ncol == 0 {
            continue;
        }
        nodes += 1;
        rank += basis.rank();
        c_rank += expected.ncol;
        if basis.skeleton.iter().map(|&j| j as i32).eq(c.skeleton(i).iter().copied())
            && basis.matrix.len() == expected.data.len()
        {
            same += 1;
            worst = worst.max(relative_error(&basis.matrix, &expected.data));
        }
    }
    println!(
        "{D}-D dof {dof} at {tolerance:e}: {same} of {nodes} skeletons equal, their U to {worst:.1e}, \
         ranks {rank} and {c_rank}"
    );
    assert!(nodes > 200 && same * 100 >= nodes * 99, "{same} of {nodes}");
    assert!(rank.abs_diff(c_rank) * 1000 <= c_rank);
    assert!(worst < 1e-9);
    assert!(norm(ours.iter().flat_map(|b| b.matrix.iter().copied())).is_finite());
}

#[test]
fn bases_are_those_of_the_c() {
    let directory = std::env::temp_dir().join(format!("h2pack-basis-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    for tolerance in [1e-3, 1e-5] {
        let (two, three) =
            (directory.join(format!("2-{tolerance}")), directory.join(format!("3-{tolerance}")));
        generate_proxy_file(2, tolerance, 0.5..64.0, 4, &two);
        for dof in [1.0, 0.6, 5.0] {
            compare::<2>(dof, tolerance, &two);
        }
        if tolerance == 1e-3 {
            generate_proxy_file(3, tolerance, 1.0..64.0, 4, &three);
            compare::<3>(1.0, tolerance, &three);
            compare::<3>(0.6, tolerance, &three);
        }
    }
    std::fs::remove_dir_all(&directory).unwrap();
}
